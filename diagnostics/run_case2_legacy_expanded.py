"""Run the original five-seed comparison on the audited 400-state snapshot."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np


EXPANDED_SHA = '884c55f0152857b0fcf0147f5b89787854afb9ab3b3255603b05e99c4a1ed4c8'
LEGACY_MODULES = {
    'compare_case2.py': 'f13ab3f6c8eeffbf531deb962c88316960e6eb9d60a1c7dd18dcb4f392086ac8',
    'trial_training.py': 'cca9a572bde78af1afbdd531e75fb6ea78baf5f73e02a0456976430547140936',
    'rlc_pool_models.py': 'eec1a45f0a14e99b3d52cfccd7bb548a3fd4b4595b8924ab8a0fe99efbbd342b',
    'balanced_trial_training.py': '0e73f5534f0a96ed0b75ab2c83101a43218315471b74a4920b2cbbc28579dbb8',
    'grouped_multiseed_trial.py': '729a54b68a7b316fe739b9b5bf962b3ca58966e692e323e8cbf06569aecc5ce5',
}


def load_legacy(path):
    path = path.resolve(strict=True)
    if path.is_dir():
        sources = {name: (path / name).read_bytes() for name in LEGACY_MODULES}
    else:
        with ZipFile(path) as archive:
            sources = {name: archive.read(name) for name in LEGACY_MODULES}
    for name, content in sources.items():
        if hashlib.sha256(content).hexdigest() != LEGACY_MODULES[name]:
            raise ValueError(f'Original comparison module differs from the verified version: {name}')
    sys.path.insert(0, str(path))
    import compare_case2
    return compare_case2


def load_expanded(legacy, source):
    archive = source / 'snapshot.npz'
    audit = legacy.shared.read_json(source / 'audit.json')
    if (audit['status'] != 'PASS_ALL_CURRENT_SAMPLES' or audit['snapshot_sha256'] != EXPANDED_SHA
            or legacy.shared.sha(archive) != EXPANDED_SHA):
        raise ValueError('Expected the exact audited 400-state snapshot')
    with np.load(archive, allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved.files}
    original_count = audit['original_confirmed']
    hashes = list(map(str, data['physical_hash']))
    if (original_count != 24 or len(hashes) != 400 or len(set(hashes)) != 400
            or not np.all(data['label_tier'] == 'confirmed')):
        raise ValueError('Unexpected audited sample count, identities or label tiers')
    metadata = legacy.shared.read_json(source / 'confirmed_outcomes.json')
    provenance = audit['observation_and_endpoint_provenance']
    if (len(metadata) != 376 or len(provenance) != 376
            or data['virtual_mask'].shape != (400, len(legacy.shared.COMPONENTS))):
        raise ValueError('Missing outcome metadata or six-way virtual repair features')
    states = ['OLD_' + str(i) for i in range(original_count)]
    outcomes = {}
    for i, (row, entry) in enumerate(zip(metadata, provenance), original_count):
        state = row['state_id']
        part_values = [float(row['parameters'][p]) for p in legacy.shared.COMPONENTS]
        physical_hash = hashlib.sha256(json.dumps(part_values, separators=(',', ':')).encode()).hexdigest()
        expected = [1 / row['lambda_high'], 1 / row['lambda_low'], row['Y']]
        actual = [data[key][i] for key in ('Y_lower', 'Y_upper', 'Y_midpoint')]
        if (state in outcomes or state != entry['state'] or row['status'] != 'confirmed'
                or physical_hash != hashes[i] or set(row['factors']) != set(entry['changed'])
                or not np.allclose(actual, expected, rtol=1e-7, atol=1e-10)):
            raise ValueError(f'Outcome does not match the audited graph and label for {state}')
        states.append(state)
        # Restore the original cohort metadata supplied to yesterday's splitter.
        outcomes[state] = dict(row, cohort=entry['cohort'])
    data['state_id'] = np.asarray(states)

    labels, split = legacy.group_split_8_1_1(
        states, outcomes, data['Y_midpoint'], legacy.SPLIT_SEED, data['virtual_mask'],
        prioritize_repair=True, require_all_six=True)
    assignment = dict(zip(states, labels))
    links = legacy.verify_repair_groups(outcomes, assignment)
    for state, row in outcomes.items():
        row['cohort'] = assignment[state]
    indices = tuple(np.flatnonzero(np.asarray(labels) == name) for name in ('train', 'val', 'test'))
    truth = legacy.shared.restored_truth(list(outcomes.values()))
    cases = legacy.unified_test_cases(outcomes, truth, data, indices[2])
    counts = Counter(case['kind'] for case in cases)
    print(f"Legacy split: {split['achieved']}; scoreable per seed: "
          f"single={counts['single']}, multiple={counts['multiple']}, total={len(cases)}", flush=True)
    if not counts['single'] or not counts['multiple']:
        raise ValueError('The original split and evaluation rules did not yield both scoreable fault kinds')
    return data, states, assignment, split, links, truth, cases, outcomes, indices


def add_combined_metrics(summary):
    def combined(single, multiple):
        n = single['n_per_seed'] + multiple['n_per_seed']
        hits = [s + m for s, m in zip(single['hits_by_seed'], multiple['hits_by_seed'], strict=True)]
        return dict(n_per_seed=n, hits_by_seed=hits, total_hits=sum(hits),
                    total_scored=n * len(hits), mean_top1=sum(hits) / (n * len(hits)))

    for name, model in summary['models'].items():
        model['combined'] = combined(model['single'], model['multiple'])
        print(f"{name:13} combined Top-1 {model['combined']['mean_top1']:.1%} "
              f"({model['combined']['total_hits']}/{model['combined']['total_scored']} across seeds)", flush=True)
    baseline = summary['voltage_drop_baseline']['repair']
    baseline['combined'] = combined(*[
        dict(n_per_seed=baseline[kind]['n'], hits_by_seed=[baseline[kind]['top1_correct']])
        for kind in ('single', 'multiple')])
    summary['combined_label'] = 'Micro-averaged top-1 over single-fault identity proxies and strict multifault repair winners'


def check_expansion(legacy, base, data):
    previous = base / 'trial_training_20261205_214524' / 'snapshot.npz'
    if not previous.is_file():
        return {'status': 'PREVIOUS_SNAPSHOT_UNAVAILABLE'}
    if legacy.shared.sha(previous) != legacy.SNAPSHOT_SHA256:
        raise ValueError('The prior 203-state snapshot differs from the original comparison input')
    index = {str(value): i for i, value in enumerate(data['sample_id'])}
    with np.load(previous, allow_pickle=False) as old:
        old_ids = list(map(str, old['sample_id']))
        missing = set(old_ids) - index.keys()
        if missing:
            raise ValueError(f'{len(missing)} of the original 203 samples are absent from the supplied 400-state snapshot')
        indices = [index[sample] for sample in old_ids]
        for key in ('Y_lower', 'Y_upper', 'Y_midpoint'):
            if not np.allclose(data[key][indices], old[key], rtol=1e-7, atol=1e-10):
                raise ValueError(f'Labels differ from the original comparison on overlapping samples: {key}')
    return {'status': 'ORIGINAL_SAMPLES_AND_Y_RETAINED', 'original_samples': len(old_ids),
            'additional_samples': len(index) - len(old_ids)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path(os.environ.get('HWC_BASE', 'D:/HWC')))
    parser.add_argument('--snapshot', type=Path, default=os.environ.get('HWC_LEGACY_EXPANDED_FROM'))
    parser.add_argument('--output', type=Path, default=os.environ.get('HWC_LEGACY_EXPANDED_OUTPUT'))
    parser.add_argument('--legacy', type=Path)
    args = parser.parse_args()
    if not args.snapshot or not args.output:
        parser.error('Set the audited snapshot directory and a new output directory')
    if args.output.resolve().is_relative_to((args.base / 'v2').resolve()):
        parser.error('Output must be outside the live v2 campaign')
    if args.legacy is None:
        archive = args.base / 'Case2_Original_Model_Comparison.zip'
        args.legacy = archive if archive.is_file() else archive.with_suffix('')
    legacy = load_legacy(args.legacy)
    if args.output.exists():
        raise ValueError('Choose a new output directory')
    print('Reading the audited snapshot and rebuilding the original family split.', flush=True)
    loaded = load_expanded(legacy, args.snapshot)
    expansion = check_expansion(legacy, args.base, loaded[0])
    # Only the snapshot loader and snapshot identity are adapted. The original
    # normalization, model code, fitting, selection and scoring remain in use.
    legacy.load_snapshot = lambda _: loaded
    legacy.SNAPSHOT_SHA256 = EXPANDED_SHA
    args.epochs, args.batch_size, args.lr, args.threads = 100, 16, .001, 1
    args.seeds = [52, 53, 54, 55, 56]
    legacy.run(args)
    report = args.output / 'summary.json'
    summary = legacy.shared.read_json(report)
    add_combined_metrics(summary)
    summary['dataset_expansion_check'] = expansion
    summary['original_comparison_source_sha256'] = LEGACY_MODULES
    temporary = report.with_suffix('.tmp')
    legacy.shared.write_json(temporary, summary)
    temporary.replace(report)


if __name__ == '__main__':
    main()
