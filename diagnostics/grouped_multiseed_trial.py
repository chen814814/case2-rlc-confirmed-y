"""Repeat Case2 model comparison on the frozen restoration-grouped split.

Reuses a verified snapshot. No live MATLAB files or formal labels are changed.
The original test has already been inspected, so results remain exploratory.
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
from balanced_trial_training import verified_outcomes


def verify_repair_groups(outcomes, assignment):
    """Fail if any observed direct restoration parent/child crosses a split."""
    def factor_key(factors):
        return tuple(sorted(factors.items()))

    index = {}
    for row in outcomes.values():
        key = factor_key(row['factors'])
        if key in index:
            raise ValueError('Ambiguous factor state in verified outcomes')
        index[key] = row
    edges = []
    missing = 0
    for base in outcomes.values():
        if len(base['factors']) < 2:
            continue
        for part in base['factors']:
            key = factor_key({k: v for k, v in base['factors'].items() if k != part})
            child = index.get(key)
            if child is None:
                missing += 1
            else:
                edges.append((base['state_id'], child['state_id']))
    crossing = [(a, b) for a, b in edges if assignment[a] != assignment[b]]
    if crossing:
        raise ValueError(f'Restoration parent/child split leakage: {crossing[:8]}')
    return dict(checked_edges=len(edges), missing_child_edges=missing,
                crossing_edges=0, scope='verified V2 outcomes; older 24 family links unavailable')


def summary_stats(values):
    values = np.asarray(values, dtype=float)
    return dict(n=len(values), mean=float(values.mean()),
                std=float(values.std(ddof=1)) if len(values) > 1 else 0.,
                min=float(values.min()), max=float(values.max()))


def group_split_8_1_1(states, outcomes, y, split_seed):
    """Assign connected observed repair families as units, near 80/10/10."""
    parent = {s: s for s in states}

    def find(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    def factor_key(factors):
        return tuple(sorted(factors.items()))

    indexed = {}
    for row in outcomes.values():
        key = factor_key(row['factors'])
        if key in indexed:
            raise ValueError('Ambiguous factor state in verified outcomes')
        indexed[key] = row
    for row in outcomes.values():
        if len(row['factors']) < 2:
            continue
        for part in row['factors']:
            key = factor_key({k: v for k, v in row['factors'].items() if k != part})
            child = indexed.get(key)
            if child is not None:
                parent[find(row['state_id'])] = find(child['state_id'])
    components = {}
    for state in states:
        components.setdefault(find(state), []).append(state)
    groups = list(components.values())
    n = len(states)
    target = round(n / 10)
    cap = target + 3
    if max(map(len, groups)) > n - 2 * (target - 3):
        raise ValueError('Largest restoration component leaves too few samples for validation/test: '
                         + str(sorted(map(len, groups), reverse=True)[:12]))
    ix = {s: i for i, s in enumerate(states)}
    # Development-only stratification: Y labels were already viewed in prior trial.
    bins = np.searchsorted(np.quantile(y, [.25, .5, .75]), y, side='right')
    strata = [str(bins[i]) + '_' +
              ('old' if states[i].startswith('OLD_') else
               str(len(outcomes[states[i]]['factors']))) for i in range(n)]
    overall = Counter(strata)
    best = None
    for trial in range(24):
        rng = np.random.default_rng(split_seed + trial)
        order = rng.permutation(len(groups))
        # Only retain one seeded path for each pair of validation/test sizes.
        dp = {(0, 0): ()}
        for position, gi in enumerate(order):
            size = len(groups[gi])
            nxt = {}
            entries = list(dp.items())
            rng.shuffle(entries)
            for (v, te), choices in entries:
                labels = list(('train', 'val', 'test'))
                rng.shuffle(labels)
                for label in labels:
                    nv = v + (size if label == 'val' else 0)
                    nt = te + (size if label == 'test' else 0)
                    if nv <= cap and nt <= cap and (nv, nt) not in nxt:
                        nxt[(nv, nt)] = choices + ((gi, label),)
            dp = nxt
        options = [(abs(v - target) + abs(te - target), v, te, choices)
                   for (v, te), choices in dp.items()
                   if v >= target - 3 and te >= target - 3]
        if not options:
            continue
        distance = min(x[0] for x in options)
        for _, v, te, choices in options:
            if abs(v - target) + abs(te - target) != distance:
                continue
            result = {s: label for gi, label in choices for s in groups[gi]}
            counts = Counter(result.values())
            imbalance = 0.
            for label, count in (('val', v), ('test', te)):
                actual = Counter(strata[ix[s]] for s, value in result.items()
                                 if value == label)
                imbalance += sum(abs(actual[k] - count * overall[k] / n)
                                 for k in overall)
            score = distance * 1000 + imbalance
            if best is None or score < best[0]:
                best = (score, result, counts)
    if best is None:
        raise ValueError('No near-8:1:1 partition keeps observed repair components intact; '
                         'component sizes=' + str(sorted(map(len, groups), reverse=True)[:20]))
    labels = [best[1][s] for s in states]
    info = dict(target_approximately=dict(train=n-2*target, val=target, test=target),
                achieved=dict(best[2]), components=len(groups),
                largest_components=sorted(map(len, groups), reverse=True)[:12],
                split_seed=split_seed, stratification='old/new cardinality and Y quartiles; '
                'development only, because earlier test labels were viewed')
    return labels, info


def run(args):
    import torch

    if args.output.exists():
        raise ValueError('Choose a new output directory: ' + str(args.output))
    if args.repeats < 2 or min(args.epochs, args.patience, args.batch_size, args.threads) < 1:
        raise ValueError('Require at least two repeats and positive training options')
    if args.lr <= 0:
        raise ValueError('Learning rate must be positive')
    source = args.snapshot.resolve(strict=True)
    manifest = t.read_json(source / 'snapshot_manifest.json')
    path = source / 'snapshot.npz'
    if t.sha(path) != manifest['snapshot_sha256']:
        raise ValueError('Frozen snapshot hash mismatch')
    with np.load(path, allow_pickle=False) as f:
        data = {name: f[name].copy() for name in f.files}
    states = list(map(str, data['state_id']))
    if len(states) != manifest['sample_count'] or len(set(states)) != len(states):
        raise ValueError('Snapshot sample identities differ')
    original_labels = list(map(str, data['partition']))
    labels = original_labels.copy()
    if set(labels) != {'train', 'val', 'test'} or any(x != 'confirmed' for x in data['label_tier']):
        raise ValueError('Frozen partitions or label tier differ')
    assignment = dict(zip(states, labels))
    outcomes = verified_outcomes(args.base, manifest, states)
    if any(assignment[k] != v['cohort'] for k, v in outcomes.items()):
        raise ValueError('Outcome original cohort differs from frozen graph split')
    split_info = dict(mode='original_frozen', original_partitions=dict(Counter(labels)))
    if args.split_mode == 'group_8_1_1':
        labels, new_info = group_split_8_1_1(states, outcomes,
                                             np.asarray(data['Y_midpoint'], dtype=float),
                                             args.split_seed)
        assignment = dict(zip(states, labels))
        split_info = dict(mode='group_8_1_1', original_partitions=dict(Counter(original_labels)),
                          **new_info)
    links = verify_repair_groups(outcomes, assignment)
    for outcome in outcomes.values():
        outcome['cohort'] = assignment[outcome['state_id']]
    truth = t.restored_truth(list(outcomes.values()))
    train, val, test = (np.flatnonzero(np.asarray(labels) == k)
                        for k in ('train', 'val', 'test'))
    args.output.mkdir(parents=True)
    torch.set_num_threads(args.threads)
    data['partition'] = np.asarray(labels)
    norm, scalers = t.normalized(data, train)
    np.savez_compressed(args.output / 'normalization.npz', **scalers)
    t.write_json(args.output / 'split_audit.json',
                 dict(source_snapshot=str(path), source_sha256=manifest['snapshot_sha256'],
                      partitions=dict(Counter(labels)), repair_relation_audit=links,
                      split=split_info,
                      seed_list=[args.first_seed + i for i in range(args.repeats)],
                      scope='Independent development copy. Original snapshot unchanged. '
                            'Test labels were previously viewed.'))
    baselines = {}
    for kind, (pred, info) in t.baselines(data, train, val).items():
        baselines[kind] = dict(test=t.evaluate(data['Y_midpoint'][test],
                                               data['Y_lower'][test],
                                               data['Y_upper'][test], pred[test]),
                               training=info)
    network_rows = []
    prediction_rows = []
    for repeat in range(args.repeats):
        seed = args.first_seed + repeat
        seed_out = args.output / ('seed_' + str(seed))
        seed_out.mkdir()
        args.seed = seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        for kind in t.NETWORKS:
            print(f'Seed {seed} ({repeat + 1}/{args.repeats}): {kind}', flush=True)
            pred, virtual, info = t.train_network(kind, data, norm, train, val,
                                                  args, seed_out)
            score = t.evaluate(data['Y_midpoint'][test], data['Y_lower'][test],
                               data['Y_upper'][test], pred[test])
            rank = t.repair_metrics(truth, data, virtual, test)
            network_rows.append(dict(seed=seed, model=kind, test=score,
                                     training=info, repair=rank))
            for i in test:
                prediction_rows.append(dict(seed=seed, model=kind, state_id=states[i],
                                            Y=float(data['Y_midpoint'][i]),
                                            prediction=float(pred[i])))
        t.write_json(args.output / 'progress.json',
                     dict(completed_seeds=[args.first_seed + i for i in range(repeat + 1)]))
    with (args.output / 'test_predictions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)
    with (args.output / 'seed_scores.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['seed', 'model', 'test_MAE', 'test_RMSE',
                                                'interval_MAE', 'best_epoch',
                                                'repair_evaluable', 'repair_top1'])
        writer.writeheader()
        for row in network_rows:
            writer.writerow(dict(seed=row['seed'], model=row['model'],
                                 test_MAE=row['test']['MAE'], test_RMSE=row['test']['RMSE'],
                                 interval_MAE=row['test']['interval_MAE'],
                                 best_epoch=row['training']['best_epoch'],
                                 repair_evaluable=row['repair']['evaluable_test_groups'],
                                 repair_top1=row['repair']['top1_accuracy']))
    stats = {}
    for kind in t.NETWORKS:
        rows = [r for r in network_rows if r['model'] == kind]
        stats[kind] = dict(test_MAE=summary_stats([r['test']['MAE'] for r in rows]),
                           test_RMSE=summary_stats([r['test']['RMSE'] for r in rows]),
                           interval_MAE=summary_stats([r['test']['interval_MAE'] for r in rows]),
                           repair_top1=summary_stats([r['repair']['top1_accuracy'] for r in rows])
                           if all(r['repair']['top1_accuracy'] is not None for r in rows)
                           else None,
                           repair_evaluable=rows[0]['repair']['evaluable_test_groups'],
                           repair_status=rows[0]['repair']['status'])
    comparisons = {}
    physical = {r['seed']: r['test']['MAE']
                for r in network_rows if r['model'] == 'Physical'}
    for kind in ('Identity', 'NoMechanism', 'MLP'):
        differences = [physical[r['seed']] - r['test']['MAE']
                       for r in network_rows if r['model'] == kind]
        comparisons['Physical_minus_' + kind] = dict(
            differences_by_seed=[float(x) for x in differences],
            paired=summary_stats(differences),
            physical_better_seeds=sum(x < 0 for x in differences))
    report = dict(schema='case2_grouped_multiseed_trial_v1',
                  source_snapshot_sha256=manifest['snapshot_sha256'],
                  partitions=dict(Counter(labels)), group_check=links,
                  split=split_info,
                  repeats=args.repeats, seeds=[args.first_seed + i for i in range(args.repeats)],
                  networks=stats, paired_comparisons=comparisons,
                  baselines=baselines, per_seed=network_rows,
                  limitation='Original held-out test was viewed previously; trial only. '
                             'Repair ranking has few strict test groups.')
    t.write_json(args.output / 'summary.json', report)
    compact = dict(partitions=report['partitions'], group_check=links,
                   network_test_MAE={kind: dict(mean=val['test_MAE']['mean'],
                                                std=val['test_MAE']['std'],
                                                repair_evaluable=val['repair_evaluable'],
                                                repair_top1=val['repair_top1'])
                                     for kind, val in stats.items()},
                   paired_physical_wins={kind: dict(wins=val['physical_better_seeds'],
                                                    repeats=args.repeats,
                                                    mean_MAE_difference=val['paired']['mean'])
                                         for kind, val in comparisons.items()},
                   baseline_test_MAE={kind: val['test']['MAE']
                                      for kind, val in baselines.items()})
    print(json.dumps(compact, indent=2), flush=True)
    print('Output:', args.output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path('D:/HWC'))
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--split-mode', choices=('original_frozen', 'group_8_1_1'),
                        default='original_frozen')
    parser.add_argument('--split-seed', type=int, default=20261205)
    parser.add_argument('--first-seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--threads', type=int, default=1)
    run(parser.parse_args())
