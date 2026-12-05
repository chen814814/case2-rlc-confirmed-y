"""Balanced exploratory resplit of an audited Case2 trial snapshot.

The original frozen train/val/test labels and live campaign are untouched.
The new test split is a development comparison, since the original test was seen.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random

import numpy as np
import trial_training as t

SPLITS = ('train', 'val', 'test')
RATIOS = (.6, .2, .2)


def balanced_labels(y, cardinality, seed):
    """Stratify old/single/pair/triple samples and Y quartiles within each."""
    y = np.asarray(y)
    cardinality = np.asarray(cardinality)
    if y.ndim != 1 or cardinality.shape != y.shape or not np.isfinite(y).all():
        raise ValueError('Invalid stratification arrays')
    rng = np.random.default_rng(seed)
    labels = np.full(len(y), '', dtype='<U5')
    allocations = []
    for category in ('old', '1', '2', '3'):
        members = np.flatnonzero(cardinality == category)
        members = members[np.argsort(y[members], kind='stable')]
        if not len(members):
            continue
        for bin_indices in np.array_split(members, min(4, len(members))):
            counts = np.floor(np.asarray(RATIOS) * len(bin_indices)).astype(int)
            fractions = np.asarray(RATIOS) * len(bin_indices) - counts
            for k in np.argsort(-fractions, kind='stable')[:len(bin_indices) - sum(counts)]:
                counts[k] += 1
            choices = np.repeat(SPLITS, counts)
            rng.shuffle(choices)
            labels[bin_indices] = choices
            allocations.append(dict(category=category, bin_size=len(bin_indices),
                                    counts=dict(zip(SPLITS, map(int, counts)))))
    counts = Counter(labels)
    if np.any(labels == '') or any(counts[name] == 0 for name in SPLITS):
        raise ValueError('Stratification did not cover all samples')
    return labels, allocations


def verified_outcomes(base, manifest, states):
    """Read only the outcomes in the immutable snapshot and verify their hashes."""
    results = {}
    for entry in manifest['provenance']:
        path = base / 'v2' / 'results' / 'outcomes' / (entry['state'] + '.json')
        if t.sha(path) != entry['outcome_sha256']:
            raise ValueError('Outcome changed after snapshot: ' + entry['state'])
        row = t.read_json(path)
        if row['state_id'] != entry['state'] or row['status'] != 'confirmed':
            raise ValueError('Outcome identity changed: ' + entry['state'])
        results[entry['state']] = row
    new_states = [s for s in states if not s.startswith('OLD_')]
    if len(results) != len(new_states) or set(results) != set(new_states):
        raise ValueError('Snapshot and outcome state IDs disagree')
    return results


def repair_edges(outcomes, labels_by_state):
    """Count restoration parent-child edges spanning newly assigned splits."""
    def key(factors):
        return tuple(sorted(factors.items()))
    index = {(o['cohort'], key(o['factors'])): o for o in outcomes.values()}
    crosses = Counter()
    for o in outcomes.values():
        for part in o['factors']:
            child = index.get((o['cohort'], key({k: v for k, v in o['factors'].items()
                                                if k != part})))
            if child is not None:
                a, b = labels_by_state[o['state_id']], labels_by_state[child['state_id']]
                if a != b:
                    crosses[(a, b)] += 1
    return {a + '_to_' + b: int(v) for (a, b), v in sorted(crosses.items())}


def run(args):
    import torch
    if args.output.exists():
        raise ValueError('Choose a new output directory: ' + str(args.output))
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1:
        raise ValueError('Training options must be positive')
    source = args.snapshot.resolve(strict=True)
    manifest = t.read_json(source / 'snapshot_manifest.json')
    snapshot_path = source / 'snapshot.npz'
    if t.sha(snapshot_path) != manifest['snapshot_sha256']:
        raise ValueError('Snapshot hash mismatch')
    with np.load(snapshot_path, allow_pickle=False) as f:
        data = {key: f[key].copy() for key in f.files}
    states = list(map(str, data['state_id']))
    if (len(states) != manifest['sample_count'] or len(set(states)) != len(states)
            or not np.all(data['label_tier'] == 'confirmed')):
        raise ValueError('Snapshot identities or label tier differ')
    outcomes = verified_outcomes(args.base, manifest, states)
    card = [str(len(outcomes[s]['factors'])) if s in outcomes else 'old'
            for s in states]
    labels, allocation = balanced_labels(data['Y_midpoint'], card, args.split_seed)
    labels_by_state = dict(zip(states, labels))
    edges = repair_edges(outcomes, labels_by_state)
    args.output.mkdir(parents=True)
    torch.set_num_threads(args.threads)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    data['partition'] = labels
    train, val, test = (np.flatnonzero(labels == split) for split in SPLITS)
    split_report = dict(schema='case2_balanced_development_split_v1',
                        source_snapshot=str(snapshot_path),
                        source_sha256=manifest['snapshot_sha256'],
                        split_seed=args.split_seed, model_seed=args.seed,
                        proportions=RATIOS, counts=dict(Counter(map(str, labels))),
                        cardinality_by_split={split: dict(Counter(np.asarray(card)[labels == split]))
                                              for split in SPLITS},
                        Y_by_split={split: dict(min=float(np.min(data['Y_midpoint'][labels == split])),
                                                median=float(np.median(data['Y_midpoint'][labels == split])),
                                                max=float(np.max(data['Y_midpoint'][labels == split])))
                                    for split in SPLITS},
                        repair_parent_child_cross_split_edges=edges,
                        allocation=allocation,
                        assignments={str(s): str(label) for s, label in zip(states, labels)},
                        limitation='Exploratory: original test labels were previously viewed. '
                                   'Restoration families may cross splits; repair ranking is not evaluated.')
    t.write_json(args.output / 'split.json', split_report)
    norm, scalers = t.normalized(data, train)
    np.savez_compressed(args.output / 'normalization.npz', **scalers)
    outputs = {}
    for kind, (pred, info) in t.baselines(data, train, val).items():
        outputs[kind] = dict(pred=pred, virtual=None, training=info)
    for kind in t.NETWORKS:
        print(f'Training {kind} on {len(train)} samples...', flush=True)
        pred, _virtual, info = t.train_network(kind, data, norm, train, val, args, args.output)
        outputs[kind] = dict(pred=pred, training=info)
    rows, summary = [], {}
    for kind, item in outputs.items():
        pred = item['pred']
        scores = {name: t.evaluate(data['Y_midpoint'][idx], data['Y_lower'][idx],
                                    data['Y_upper'][idx], pred[idx])
                  for name, idx in (('val', val), ('test', test))}
        summary[kind] = dict(scores=scores, training=item['training'])
        for i in test:
            rows.append(dict(model=kind, state_id=str(data['state_id'][i]),
                             Y=float(data['Y_midpoint'][i]), prediction=float(pred[i])))
    with (args.output / 'test_predictions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    t.write_json(args.output / 'summary.json',
                 dict(schema='case2_balanced_development_results_v1',
                      source_snapshot_sha256=manifest['snapshot_sha256'],
                      counts=split_report['counts'], split_seed=args.split_seed,
                      repair_parent_child_cross_split_edges=edges,
                      models=summary, limitation=split_report['limitation']))
    print(json.dumps({kind: dict(test=item['scores']['test'])
                      for kind, item in summary.items()}, indent=2), flush=True)
    print('Development split:', split_report['counts'], flush=True)
    print('Repair edges crossing splits:', edges, flush=True)
    print('Output:', args.output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path('D:/HWC'))
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split-seed', type=int, default=20261205)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--threads', type=int, default=1)
    run(parser.parse_args())
