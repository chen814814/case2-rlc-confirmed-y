"""Fail-closed merge of original 24 and new Case2 confirmed-Y graph samples.

Use only the independent small-perturbation observations to create X. Full
loading traces are inspected solely for endpoint-label provenance. The graph
feature formulas are the same rlc_features.py used by the old 24 samples.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat

from rlc_features import (COMPONENTS, QUANTITIES, extract_features,
                          graph_schema, virtual_features)

FEATURE_OPTIONS = dict(integral_window_s=.001,
                       minimum_identification_rcond=1e-4,
                       minimum_capacitor_excitation_V=.001)
PER_SAMPLE = ('Xq', 'Xm', 'C', 'Xq_virtual', 'Xm_virtual', 'C_virtual',
              'virtual_mask', 'Y_lower', 'Y_upper', 'Y_midpoint', 'confidence',
              'sample_id', 'physical_hash', 'protocol_key', 'partition', 'label_tier')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def fail(base, issues, retryable=False):
    report = base / 'results' / 'assembly_status.json'
    atomic_json(report, dict(status='BLOCKED', issues=issues, retryable=retryable))
    raise ValueError(f'BLOCKED: {issues[:4]}; inspect {report}')


def observation_comparison(a, b, nominal, protocol):
    t = np.asarray(a['time']).reshape(-1)
    tb = np.asarray(b['time']).reshape(-1)
    base = (t >= protocol['baseline_window'][0]) & (t <= protocol['baseline_window'][1])
    if np.count_nonzero(base) < 10:
        return False
    errors = []
    for name in ('Vbus1', 'Vbus2', 'V1', 'V2', 'Ifeed1', 'Ifeed2',
                 'I1', 'I2', 'Icap1', 'Icap2', 'Itru'):
        x = np.asarray(a[name]).reshape(-1)
        y = np.interp(t, tb, np.asarray(b[name]).reshape(-1))
        scale = (nominal['Vnom'] if name.startswith('V') else
                 150 if name == 'Itru' else nominal['Imax' + name[-1]])
        for start, end in protocol['response_windows']:
            w = (t >= start) & (t <= end)
            if np.count_nonzero(w) < 10:
                return False
            rms = float(np.sqrt(np.mean((x[w] - y[w]) ** 2)))
            dynamic = max(float(np.sqrt(np.mean((y[w] - np.mean(y[base])) ** 2))),
                          protocol['dynamic_scale_floor_fraction'] * scale)
            errors.append((rms / scale, rms / dynamic))
    e = np.max(errors, axis=0)
    return bool(e[0] <= protocol['timestep_nominal_rms_tolerance'] and
                e[1] <= protocol['timestep_dynamic_rms_tolerance'])


def read_record(path_string, root, state, kind, step, nominal_ts):
    path = Path(path_string).resolve(strict=True)
    if not path.is_relative_to(root.resolve()):
        raise ValueError('MAT path escapes v2 results/raw')
    record = loadmat(path, simplify_cells=True)['record']
    if (record['state_id'] != state or record['kind'] != kind or
            not bool(record['usable']) or
            abs(float(record['Ts']) - nominal_ts) > 1e-12 or
            int(record['step_index']) != step):
        raise ValueError(f'MAT identity, physics or step check failed: {path.name}')
    return record, dict(path=str(path), sha256=sha(path))


def new_sample(outcome, root, nominal, obs, options):
    state = outcome['state_id']
    lo, hi = float(outcome['lambda_low']), float(outcome['lambda_high'])
    if not (1 <= lo < hi <= 2.25 and hi - lo <= .0050000001 and
            abs(float(outcome['Y']) - 2 / (lo + hi)) < 1e-10):
        raise ValueError('Y boundary or formula differs from confirmed protocol')
    if outcome['reason'] != 'full_grid_first_loss_10us_5us_and_independent_X':
        raise ValueError('Confirmed label has a different evidence protocol')
    raw = root / 'results' / 'raw'
    traces = []
    sources = []
    for step, path in enumerate(outcome['observation_paths'], 1):
        record, source = read_record(path, raw, state, 'observation', step,
                                     obs['Ts'][step - 1])
        if 'supply_outcome' in record or 'label_waveforms' in record:
            raise ValueError('Y-labelled trace used for X')
        for part in COMPONENTS:
            if not np.isclose(record['parameters'][part], outcome['parameters'][part],
                              rtol=1e-12, atol=1e-14):
                raise ValueError('Observation physical state differs from outcome')
        traces.append({name: record[name] for name in ('time', *QUANTITIES)})
        sources.append(source)
    if not observation_comparison(traces[0], traces[1], nominal, obs):
        raise ValueError('Independent X timestep comparison failed')
    endpoints = []
    for step, path in enumerate(outcome['endpoint_paths']):
        dt = 1 if step < 2 else 2
        record, source = read_record(path, raw, state, 'supply', dt,
                                     obs['Ts'][dt - 1])
        expected_lambda = lo if step % 2 == 0 else hi
        expected_state = 'pass' if step % 2 == 0 else 'fail'
        if (abs(float(record['multiplier']) - expected_lambda) > 1e-9 or
                record['label_metrics']['status'] != expected_state):
            raise ValueError('Y endpoint protocol or classifier differs')
        endpoints.append(source)
    # Deliberate allowlist: neither injected RLC values nor Y enter features.
    known = {**nominal, **{k: outcome['parameters'][k]
                           for k in ('P1', 'P2', 'Imax1', 'Imax2')}}
    q, mechanisms, diagnostic = extract_features(traces[1], known, obs, options)
    vq, vm, mask = virtual_features(traces[1], known, obs, options, diagnostic)
    aux = mechanisms[6:].reshape(-1)
    vaux = vm[:, 6:].reshape(6, -1)
    base = np.array([outcome['parameters']['P1'] / 1400,
                     outcome['parameters']['P2'] / 1400,
                     outcome['parameters']['Imax1'] / 50,
                     outcome['parameters']['Imax2'] / 50, .1])
    factors = outcome['factors']
    physical_hash = hashlib.sha256(json.dumps(
        [float(outcome['parameters'][p]) for p in COMPONENTS],
        separators=(',', ':')).encode()).hexdigest()
    row = dict(Xq=q, Xm=mechanisms[:6], C=np.r_[base, aux],
               Xq_virtual=vq, Xm_virtual=vm[:, :6],
               C_virtual=np.c_[np.tile(base, (6, 1)), vaux],
               virtual_mask=mask, Y_lower=1 / hi, Y_upper=1 / lo,
               Y_midpoint=float(outcome['Y']), confidence=1.,
               sample_id=physical_hash + '__ramp_2ms',
               physical_hash=physical_hash, protocol_key='ramp_2ms',
               partition=outcome['cohort'], label_tier='confirmed')
    for name in ('Xq', 'Xm', 'C', 'Xq_virtual', 'Xm_virtual', 'C_virtual'):
        if not np.isfinite(row[name]).all():
            raise ValueError(f'Nonfinite graph array {name}')
    return row, dict(state=state, observation=sources, endpoints=endpoints,
                     changed=list(factors), cohort=outcome['cohort'])


def restored_truth(outcomes):
    indexed = {tuple(sorted(o['factors'].items())): o for o in outcomes}
    result = []
    for base in outcomes:
        factors = base['factors']
        if len(factors) < 2:
            continue  # A single repair to nominal is a trivial one-way task.
        children = {}
        for part in factors:
            child_key = tuple(sorted((k, v) for k, v in factors.items() if k != part))
            child = indexed.get(child_key)
            if child is not None and child['cohort'] != base['cohort']:
                raise ValueError('Restoration family crosses a training partition')
            children[part] = child
        if any(child is None for child in children.values()):
            status, best = 'missing_confirmed_restoration_child', None
        else:
            winners = [part for part, child in children.items()
                       if child['lambda_low'] > base['lambda_high'] and
                       all(part == other or child['lambda_low'] > peer['lambda_high']
                           for other, peer in children.items())]
            status, best = ('strict_first' if len(winners) == 1 else
                            'overlapping_or_non_improving',
                            winners[0] if len(winners) == 1 else None)
        result.append(dict(base=base['state_id'], cohort=base['cohort'],
                           changed=list(factors), status=status, best=best,
                           children={p: (v['state_id'] if v else None)
                                     for p, v in children.items()}))
    return result


def assemble(base, pilot):
    base = base.resolve()
    root = base / 'v2'
    identity = root / 'results' / 'identity.json'
    pilot_check = root / 'results' / 'pilot_verified.json'
    if not identity.is_file() or not pilot_check.is_file():
        fail(root, ['V2 label identity or N0001 equivalence Pilot is missing'])
    code = root / 'code'
    protocol = json.loads((code / 'data' / 'protocol.json').read_text(encoding='utf-8-sig'))
    original = json.loads((code / 'data' / 'old_confirmed_24.json').read_text(encoding='utf-8-sig'))
    nominal, obs = protocol['nominal'], protocol['observation']
    old_path = code / 'data' / 'old_confirmed_24_graphs.npz'
    with np.load(old_path, allow_pickle=False) as source:
        old = {name: source[name] for name in source.files}
    if (len(original) != 24 or len(old['sample_id']) != 24 or
            not np.all(old['label_tier'] == 'confirmed') or
            set(old['physical_hash']) != {x['physical_hash'] for x in original}):
        fail(root, ['Original 24 confirmed labels and graph inputs disagree'])
    meta = graph_schema()
    edge = meta['edge_index']
    edge = edge[:, np.all(edge < len(QUANTITIES) + len(COMPONENTS), axis=0)]
    for name, expect in (('quantity_names', meta['quantity_names']),
                         ('mechanism_names', COMPONENTS),
                         ('quantity_feature_names', meta['quantity_feature_names']),
                         ('mechanism_feature_names', meta['mechanism_feature_names']),
                         ('edge_index', edge),
                         ('quantity_edge_index', meta['quantity_edge_index'])):
        if not np.array_equal(old[name], np.asarray(expect)):
            fail(root, [f'Original graph schema differs: {name}'])
    files = sorted((root / 'results' / 'outcomes').glob('*.json'))
    outcomes = [json.loads(f.read_text(encoding='utf-8-sig')) for f in files]
    outcomes = [o for o in outcomes if o['status'] == 'confirmed']
    if not any(o['state_id'] == 'N0001' for o in outcomes):
        fail(root, ['Pilot N0001 is missing from new outcomes'])
    new, provenance, issues, usable_outcomes = [], [], [], []
    for outcome in outcomes:
        try:
            row, source = new_sample(outcome, root, nominal, obs, FEATURE_OPTIONS)
            new.append(row)
            provenance.append(source)
            usable_outcomes.append(outcome)
        except Exception as exc:
            issues.append(dict(state=outcome.get('state_id'), reason=str(exc)))
    if pilot and issues:
        fail(root, issues)
    if not pilot:
        atomic_json(root / 'results' / 'feature_excluded.json',
                    dict(schema='hwc_v2_feature_exclusions_v1',
                         state_ids=[x['state'] for x in issues], issues=issues))
    if len({x['physical_hash'] for x in new}) != len(new) or (
            set(x['physical_hash'] for x in new) & set(old['physical_hash'])):
        fail(root, ['Duplicate or previously confirmed physical state in v2'])
    for name in PER_SAMPLE:
        if old[name].shape[0] != 24:
            fail(root, [f'Old graph array shape differs: {name}'])
        for row in new:
            if np.asarray(row[name]).shape != old[name].shape[1:]:
                fail(root, [f'New graph array shape differs: {name} in {row["sample_id"]}'])
    truth = restored_truth(usable_outcomes)
    if pilot:
        status = dict(status='PILOT_GRAPH_OK', original_confirmed=24,
                      new_graphs=len(new), feature_formula='original_rlc_features',
                      old_graph_sha256=sha(old_path),
                      extractor_sha256=sha(Path(__file__).with_name('rlc_features.py')))
        atomic_json(root / 'results' / 'pilot_graph_verified.json', status)
        atomic_json(root / 'results' / 'assembly_status.json', status)
        return status
    counts = Counter(x['partition'] for x in new)
    sizes = Counter(len(o['factors']) for o in usable_outcomes)
    component_counts = Counter(p for o in usable_outcomes for p in o['factors'])
    cross = sum(any(p.endswith('1') for p in o['factors']) and
                any(p.endswith('2') for p in o['factors']) for o in usable_outcomes)
    mixed = sum(len(o['factors']) == 3 and len({p[0] for p in o['factors']}) == 3
                for o in usable_outcomes)
    balanced = (sizes[1] >= 12 and sizes[2] >= 70 and sizes[3] >= 70 and
                counts['train'] >= 90 and counts['val'] >= 20 and counts['test'] >= 30 and
                all(component_counts[p] >= 30 for p in COMPONENTS) and
                cross >= 50 and mixed >= 20)
    if len(new) + 24 < 300 or not balanced:
        exhausted = len(files) >= len(json.loads((code / 'data' / 'candidates.json').read_text(encoding='utf-8-sig'))['candidates'])
        fail(root, [f'Trainable confirmed graph total {len(new)+24}/300; '
                    f'cardinality={dict(sizes)}, cohorts={dict(counts)}, '
                    f'cross={cross}, RLC triples={mixed}; excluded={len(issues)}'],
             retryable=not exhausted)
    merged = {name: np.concatenate((old[name], np.asarray([x[name] for x in new])))
              for name in PER_SAMPLE}
    for name, value in old.items():
        if name not in merged:
            merged[name] = value
    assembly_fingerprint = hashlib.sha256(json.dumps(dict(
        old_graph=sha(old_path), v2_identity=sha(identity),
        endpoints=[[s['sha256'] for s in p['endpoints']] for p in provenance],
        observations=[[s['sha256'] for s in p['observation']] for p in provenance],
        extractor=sha(Path(__file__).with_name('rlc_features.py'))),
        sort_keys=True).encode()).hexdigest()
    merged['audit_id'] = np.asarray(assembly_fingerprint)
    if (len(set(merged['sample_id'])) != len(merged['sample_id']) or
            not set(merged['partition']) == {'train', 'val', 'test'} or
            not all(np.isfinite(merged[name]).all() for name in
                    ('Xq', 'Xm', 'C', 'Xq_virtual', 'Xm_virtual', 'C_virtual',
                     'Y_lower', 'Y_upper', 'Y_midpoint'))):
        fail(root, ['Merged identifiers, partition or finite input checks failed'])
    output = root / 'results' / 'training_dataset'
    output.mkdir(exist_ok=True)
    tmp = output / 'graphs.tmp.npz'
    np.savez_compressed(tmp, **merged)
    tmp.replace(output / 'graphs.npz')
    truth_file = output / 'restoration_truth.json'
    atomic_json(truth_file, truth)
    report = dict(status='READY_FOR_TRAINING', samples=len(merged['sample_id']),
                  assembly_id=assembly_fingerprint,
                  original_confirmed=24, new_confirmed=len(new),
                  partitions=dict(Counter(merged['partition'])),
                  new_cardinality=dict(sizes), new_components=dict(component_counts),
                  rank_strict_first=dict(Counter(t['best'] for t in truth if t['best'])),
                  rank_missing=sum(t['status']=='missing_confirmed_restoration_child' for t in truth),
                  graph_excluded=issues,
                  cohort_isolation='all available restoration children stay in their original cohort',
                  graph_sha256=sha(output / 'graphs.npz'), old_graph_sha256=sha(old_path),
                  extractor_sha256=sha(Path(__file__).with_name('rlc_features.py')),
                  provenance=provenance)
    atomic_json(output / 'acceptance.json', report)
    atomic_json(root / 'results' / 'assembly_status.json',
                {k: v for k, v in report.items() if k != 'provenance'})
    return {k: v for k, v in report.items() if k != 'provenance'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, default=Path('D:/HWC'))
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    try:
        print(json.dumps(assemble(args.base, args.pilot), ensure_ascii=False, indent=2))
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
