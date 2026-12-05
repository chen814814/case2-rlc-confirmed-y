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


def strict_repair_truth(row, outcomes):
    children = {part: outcomes[state] for part, state in row['children'].items()}
    ordered = sorted(children, key=lambda part: -float(children[part]['lambda_low']))
    complete_order = all(float(children[a]['lambda_low']) >
                         float(children[b]['lambda_high'])
                         for a, b in zip(ordered, ordered[1:]))
    return dict(base=row['base'], changed=row['changed'], best=row['best'],
                strict_total_order=ordered if complete_order else None,
                order_status='strict_total_order' if complete_order else 'strict_best_only',
                children={part: dict(state_id=child['state_id'],
                                     Y=float(child['Y']),
                                     lambda_low=float(child['lambda_low']),
                                     lambda_high=float(child['lambda_high']))
                          for part, child in children.items()})


def unified_test_cases(outcomes, truth, data, test):
    """Label single-fault identity and confirmed multifault best repair alike."""
    ids = list(map(str, data['state_id']))
    selected = {ids[i] for i in test}
    index = {state: i for i, state in enumerate(ids)}
    cases = []
    for state in sorted(selected):
        outcome = outcomes.get(state)
        if (outcome is not None and len(outcome['factors']) == 1 and
                np.all(data['virtual_mask'][index[state]])):
            cases.append(dict(state_id=state, kind='single',
                              best=next(iter(outcome['factors'])),
                              label_basis='injected_fault_identity; benefit_not_measured'))
    for row in truth:
        if row['cohort'] != 'test' or row['status'] != 'strict_first':
            continue
        if (row['base'] in selected and
                all(child in selected for child in row['children'].values()) and
                np.all(data['virtual_mask'][index[row['base']]])):
            cases.append(dict(state_id=row['base'], kind='multiple', best=row['best'],
                              label_basis='strict_confirmed_restoration_first'))
    return sorted(cases, key=lambda x: x['state_id'])


def unified_repair_metrics(cases, virtual, data):
    index = {str(s): i for i, s in enumerate(data['state_id'])}
    details = []
    for case in cases:
        i = index[case['state_id']]
        if not np.isfinite(virtual[i]).all():
            raise ValueError('Nonfinite six-way repair prediction: ' + case['state_id'])
        order = sorted(t.COMPONENTS, key=lambda part: (virtual[i, t.COMPONENTS.index(part)],
                                                       part))
        details.append(dict(state_id=case['state_id'], kind=case['kind'],
                            actual_best=case['best'], predicted_best=order[0],
                            actual_rank=order.index(case['best']) + 1,
                            full_order=order))
    by_kind = {}
    for kind in ('single', 'multiple'):
        subset = [row for row in details if row['kind'] == kind]
        by_kind[kind] = dict(n=len(subset),
                             top1_accuracy=(sum(row['actual_rank'] == 1 for row in subset)
                                            / len(subset) if subset else None))
    return dict(status='PRELIMINARY_UNIFIED_SIX_WAY', evaluable_test_groups=len(details),
                top1_accuracy=(sum(row['actual_rank'] == 1 for row in details) / len(details)
                               if details else None),
                by_kind=by_kind, groups=details)


def group_split_8_1_1(states, outcomes, y, split_seed, virtual_mask=None,
                      prioritize_repair=False, require_all_six=False):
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
    allowance = 5 if prioritize_repair else 3
    cap = target + allowance
    if max(map(len, groups)) > n - 2 * (target - allowance):
        raise ValueError('Largest restoration component leaves too few samples for validation/test: '
                         + str(sorted(map(len, groups), reverse=True)[:12]))
    ix = {s: i for i, s in enumerate(states)}
    eligible = Counter()
    eligible_triples = Counter()
    if prioritize_repair:
        if virtual_mask is None or np.asarray(virtual_mask).shape != (n, len(t.COMPONENTS)):
            raise ValueError('Missing complete six-candidate virtual-input mask')
        for item in t.restored_truth(list(outcomes.values())):
            if item['status'] != 'strict_first':
                continue
            i = ix[item['base']]
            available = (np.all(virtual_mask[i]) if require_all_six else
                         all(bool(virtual_mask[i, t.COMPONENTS.index(part)])
                             for part in item['changed']))
            if available:
                root = find(item['base'])
                eligible[root] += 1
                eligible_triples[root] += int(len(item['changed']) == 3)
        if not eligible:
            raise ValueError('No confirmed strict repair groups have usable virtual inputs')
    reward = {gi: (eligible[find(group[0])], eligible_triples[find(group[0])])
              for gi, group in enumerate(groups)}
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
        dp = {(0, 0): (0, 0, ())}
        for position, gi in enumerate(order):
            size = len(groups[gi])
            nxt = {}
            entries = list(dp.items())
            rng.shuffle(entries)
            for (v, te), (score_groups, score_triples, choices) in entries:
                labels = list(('train', 'val', 'test'))
                rng.shuffle(labels)
                for label in labels:
                    nv = v + (size if label == 'val' else 0)
                    nt = te + (size if label == 'test' else 0)
                    if nv <= cap and nt <= cap:
                        gain, gain_triples = reward[gi] if label == 'test' else (0, 0)
                        candidate = (score_groups + gain, score_triples + gain_triples,
                                     choices + ((gi, label),))
                        previous = nxt.get((nv, nt))
                        if previous is None or candidate[:2] > previous[:2]:
                            nxt[(nv, nt)] = candidate
            dp = nxt
        options = [(abs(v - target) + abs(te - target), v, te, value)
                   for (v, te), value in dp.items()
                   if v >= target - allowance and te >= target - allowance]
        if not options:
            continue
        if not prioritize_repair:
            distance = min(x[0] for x in options)
            options = [x for x in options if x[0] == distance]
        for distance, v, te, (score_groups, score_triples, choices) in options:
            result = {s: label for gi, label in choices for s in groups[gi]}
            counts = Counter(result.values())
            imbalance = 0.
            for label, count in (('val', v), ('test', te)):
                actual = Counter(strata[ix[s]] for s, value in result.items()
                                 if value == label)
                imbalance += sum(abs(actual[k] - count * overall[k] / n)
                                 for k in overall)
            if prioritize_repair:
                rank = (score_groups, score_triples, -distance, -imbalance)
                if best is None or rank > best[0]:
                    best = (rank, result, counts)
            else:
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
    if prioritize_repair:
        info['eligible_strict_groups_in_snapshot'] = int(sum(eligible.values()))
        info['eligible_strict_test_groups_selected'] = int(sum(
            eligible[find(group[0])] for group in groups
            if best[1][group[0]] == 'test'))
        info['test_group_selection'] = 'maximize complete strict repair groups, then triples, '
        info['test_group_selection'] += 'then closeness to 8:1:1 and feature balance'
        if info['eligible_strict_test_groups_selected'] < 1:
            raise ValueError('No scorable test repair group fits a near-8:1:1 connected split')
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
    if args.split_mode in ('group_8_1_1', 'repair_8_1_1', 'unified_8_1_1'):
        prioritize = args.split_mode in ('repair_8_1_1', 'unified_8_1_1')
        labels, new_info = group_split_8_1_1(states, outcomes,
                                             np.asarray(data['Y_midpoint'], dtype=float),
                                             args.split_seed, data['virtual_mask'],
                                             prioritize_repair=prioritize,
                                             require_all_six=args.split_mode == 'unified_8_1_1')
        assignment = dict(zip(states, labels))
        split_info = dict(mode=args.split_mode, original_partitions=dict(Counter(original_labels)),
                          **new_info)
    links = verify_repair_groups(outcomes, assignment)
    for outcome in outcomes.values():
        outcome['cohort'] = assignment[outcome['state_id']]
    truth = t.restored_truth(list(outcomes.values()))
    if args.split_mode in ('repair_8_1_1', 'unified_8_1_1'):
        actual_strict = sum(row['cohort'] == 'test' and row['status'] == 'strict_first'
                            for row in truth)
        if actual_strict < split_info['eligible_strict_test_groups_selected']:
            raise ValueError('Repair group selection and truth reconstruction disagree')
    train, val, test = (np.flatnonzero(np.asarray(labels) == k)
                        for k in ('train', 'val', 'test'))
    cases = unified_test_cases(outcomes, truth, data, test)
    if args.split_mode == 'unified_8_1_1':
        counts = Counter(case['kind'] for case in cases)
        if counts['single'] < 1 or counts['multiple'] < 1:
            raise ValueError('Six-way test requires single and multiple fault cases: '
                             + str(dict(counts)))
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
    t.write_json(args.output / 'unified_test_cases.json', cases)
    baselines = {}
    for kind, (pred, info) in t.baselines(data, train, val).items():
        baselines[kind] = dict(test=t.evaluate(data['Y_midpoint'][test],
                                               data['Y_lower'][test],
                                               data['Y_upper'][test], pred[test]),
                               training=info)
    network_rows = []
    prediction_rows = []
    repair_orders = []
    physical_virtual = []
    physical_base = []
    strict_truth = {row['base']: row for row in truth
                    if row['cohort'] == 'test' and row['status'] == 'strict_first'}
    case_truth = {row['state_id']: row for row in cases}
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
            rank = unified_repair_metrics(cases, virtual, data)
            if (args.split_mode in ('repair_8_1_1', 'unified_8_1_1') and
                    rank['by_kind']['multiple']['n'] <
                    split_info['eligible_strict_test_groups_selected']):
                raise ValueError('Test repair group lost virtual inputs during prediction')
            network_rows.append(dict(seed=seed, model=kind, test=score,
                                     training=info, repair=rank))
            if kind == 'Physical':
                physical_virtual.append(virtual.copy())
                physical_base.append(pred.copy())
            for i in test:
                prediction_rows.append(dict(seed=seed, model=kind, state_id=states[i],
                                            Y=float(data['Y_midpoint'][i]),
                                            prediction=float(pred[i])))
                valid = [j for j in range(len(t.COMPONENTS))
                         if bool(data['virtual_mask'][i, j]) and np.isfinite(virtual[i, j])]
                ordered = sorted(valid, key=lambda j: (virtual[i, j], t.COMPONENTS[j]))
                ranks = {j: position for position, j in enumerate(ordered, 1)}
                for j, name in enumerate(t.COMPONENTS):
                    repair_orders.append(dict(seed=seed, model=kind, state_id=states[i],
                                              component=name, rank=ranks.get(j, ''),
                                              predicted_repaired_Y=(float(virtual[i, j])
                                                                    if j in ranks else ''),
                                              estimated_improvement=(float(pred[i]-virtual[i, j])
                                                                     if j in ranks else ''),
                                              actual_strict_best=(strict_truth[states[i]]['best']
                                                                  if states[i] in strict_truth else ''),
                                              actual_unified_best=(case_truth[states[i]]['best']
                                                                   if states[i] in case_truth else '')))
        t.write_json(args.output / 'progress.json',
                     dict(completed_seeds=[args.first_seed + i for i in range(repeat + 1)]))
    with (args.output / 'test_predictions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)
    with (args.output / 'seed_scores.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['seed', 'model', 'test_MAE', 'test_RMSE',
                                                'interval_MAE', 'best_epoch',
                                                'repair_evaluable', 'repair_top1',
                                                'single_n', 'single_top1',
                                                'multiple_n', 'multiple_top1'])
        writer.writeheader()
        for row in network_rows:
            writer.writerow(dict(seed=row['seed'], model=row['model'],
                                 test_MAE=row['test']['MAE'], test_RMSE=row['test']['RMSE'],
                                 interval_MAE=row['test']['interval_MAE'],
                                 best_epoch=row['training']['best_epoch'],
                                 repair_evaluable=row['repair']['evaluable_test_groups'],
                                 repair_top1=row['repair']['top1_accuracy'],
                                 single_n=row['repair']['by_kind']['single']['n'],
                                 single_top1=row['repair']['by_kind']['single']['top1_accuracy'],
                                 multiple_n=row['repair']['by_kind']['multiple']['n'],
                                 multiple_top1=row['repair']['by_kind']['multiple']['top1_accuracy']))
    with (args.output / 'repair_orders.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(repair_orders[0]))
        writer.writeheader()
        writer.writerows(repair_orders)
    consensus = []
    consensus_by_state = {}
    for i in test:
        predictions = {}
        base_mean = float(np.mean([p[i] for p in physical_base]))
        for j, name in enumerate(t.COMPONENTS):
            values = [float(v[i, j]) for v in physical_virtual if np.isfinite(v[i, j])]
            if bool(data['virtual_mask'][i, j]) and len(values) == args.repeats:
                predictions[name] = dict(mean=float(np.mean(values)),
                                         std=float(np.std(values, ddof=1)))
        ordered = sorted(predictions, key=lambda name: (predictions[name]['mean'], name))
        consensus_by_state[states[i]] = ordered
        ranks = {name: position for position, name in enumerate(ordered, 1)}
        for name in t.COMPONENTS:
            value = predictions.get(name)
            consensus.append(dict(state_id=states[i], component=name,
                                  rank=ranks.get(name, ''),
                                  predicted_repaired_Y_mean=value['mean'] if value else '',
                                  predicted_repaired_Y_std=value['std'] if value else '',
                                  estimated_improvement_mean=(base_mean - value['mean'])
                                  if value else '',
                                  actual_strict_best=(strict_truth[states[i]]['best']
                                                      if states[i] in strict_truth else ''),
                                  actual_unified_best=(case_truth[states[i]]['best']
                                                       if states[i] in case_truth else '')))
    with (args.output / 'physical_consensus_repair_order.csv').open(
            'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(consensus[0]))
        writer.writeheader()
        writer.writerows(consensus)
    consensus_details = []
    for case in cases:
        ordered = consensus_by_state[case['state_id']]
        if len(ordered) != len(t.COMPONENTS):
            raise ValueError('Six-way consensus lost a candidate: ' + case['state_id'])
        consensus_details.append(dict(state_id=case['state_id'], kind=case['kind'],
                                      actual_best=case['best'], predicted_best=ordered[0],
                                      actual_rank=ordered.index(case['best']) + 1))
    by_kind = {}
    for kind in ('single', 'multiple'):
        subset = [row for row in consensus_details if row['kind'] == kind]
        by_kind[kind] = dict(n=len(subset),
                             top1_correct=sum(row['actual_rank'] == 1 for row in subset),
                             top1_accuracy=(sum(row['actual_rank'] == 1 for row in subset)
                                            / len(subset) if subset else None))
    consensus_score = dict(evaluable_test_cases=len(consensus_details),
                           top1_correct=sum(row['actual_rank'] == 1 for row in consensus_details),
                           top1_accuracy=(sum(row['actual_rank'] == 1
                                              for row in consensus_details) /
                                          len(consensus_details) if consensus_details else None),
                           by_kind=by_kind, details=consensus_details,
                           note='All six virtual one-at-a-time repairs are ranked without using '
                                'the true changed set. Single-fault truth is injected identity, '
                                'not measured improvement; multifault truth is confirmed first.')
    t.write_json(args.output / 'strict_test_repair_truth.json',
                 [strict_repair_truth(row, outcomes)
                  for row in truth if row['cohort'] == 'test' and row['status'] == 'strict_first'])
    stats = {}
    for kind in t.NETWORKS:
        rows = [r for r in network_rows if r['model'] == kind]
        stats[kind] = dict(test_MAE=summary_stats([r['test']['MAE'] for r in rows]),
                           test_RMSE=summary_stats([r['test']['RMSE'] for r in rows]),
                           interval_MAE=summary_stats([r['test']['interval_MAE'] for r in rows]),
                           repair_top1=summary_stats([r['repair']['top1_accuracy'] for r in rows])
                           if all(r['repair']['top1_accuracy'] is not None for r in rows)
                           else None,
                           repair_single_top1=summary_stats([
                               r['repair']['by_kind']['single']['top1_accuracy'] for r in rows])
                           if all(r['repair']['by_kind']['single']['top1_accuracy'] is not None
                                  for r in rows) else None,
                           repair_multiple_top1=summary_stats([
                               r['repair']['by_kind']['multiple']['top1_accuracy'] for r in rows])
                           if all(r['repair']['by_kind']['multiple']['top1_accuracy'] is not None
                                  for r in rows) else None,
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
                  physical_consensus_repair=consensus_score,
                  limitation='Original held-out test was viewed previously; trial only. '
                             'Single-fault ranking uses injected fault identity; '
                             'multifault ranking uses confirmed strict restoration first.')
    t.write_json(args.output / 'summary.json', report)
    compact = dict(partitions=report['partitions'], group_check=links,
                   network_test_MAE={kind: dict(mean=val['test_MAE']['mean'],
                                                std=val['test_MAE']['std'],
                                                repair_evaluable=val['repair_evaluable'],
                                                repair_top1=val['repair_top1'],
                                                single_top1=val['repair_single_top1'],
                                                multiple_top1=val['repair_multiple_top1'])
                                     for kind, val in stats.items()},
                   paired_physical_wins={kind: dict(wins=val['physical_better_seeds'],
                                                    repeats=args.repeats,
                                                    mean_MAE_difference=val['paired']['mean'])
                                         for kind, val in comparisons.items()},
                   baseline_test_MAE={kind: val['test']['MAE']
                                      for kind, val in baselines.items()},
                   physical_consensus_repair={key: consensus_score[key] for key in
                                              ('evaluable_test_cases', 'top1_correct',
                                               'top1_accuracy', 'by_kind')})
    print(json.dumps(compact, indent=2), flush=True)
    print('Output:', args.output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path('D:/HWC'))
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--split-mode', choices=('original_frozen', 'group_8_1_1',
                                                 'repair_8_1_1', 'unified_8_1_1'),
                        default='original_frozen')
    parser.add_argument('--split-seed', type=int, default=20261205)
    parser.add_argument('--first-seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--threads', type=int, default=1)
    run(parser.parse_args())
