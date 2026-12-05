"""Isolated Case2 confirmed-Y trial: graph regression and virtual repair ranking.

Run on the simulation server. Reads the frozen V2 code/results, writes ONLY to
--output. Never changes the live campaign or the formal >=300 assembly gate.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np


FIELDS = ('Xq', 'Xm', 'C', 'Xq_virtual', 'Xm_virtual', 'C_virtual',
          'virtual_mask', 'Y_lower', 'Y_upper', 'Y_midpoint', 'confidence',
          'sample_id', 'physical_hash', 'protocol_key', 'partition', 'label_tier')
COMPONENTS = ('Rf1', 'Lf1', 'Cf1', 'Rf2', 'Lf2', 'Cf2')
NETWORKS = ('Physical', 'Identity', 'MLP', 'NoMechanism')
BASELINES = ('Mean', 'SmallVariablesRidge', 'UtilizationRidge', 'VoltageDropRidge')


def restored_truth(outcomes):
    """Derive held-out repair comparisons from confirmed children in the same split."""
    def key(factors):
        return tuple(sorted(factors.items()))

    indexed = {(o['cohort'], key(o['factors'])): o for o in outcomes}
    truth = []
    for base in outcomes:
        factors = base['factors']
        if len(factors) < 2:
            continue
        children = {part: indexed.get((base['cohort'], key({k: v for k, v in factors.items()
                                                           if k != part})))
                    for part in factors}
        if any(v is None for v in children.values()):
            status, best = 'missing_confirmed_restoration_child', None
        else:
            winners = [part for part, child in children.items()
                       if child['lambda_low'] > base['lambda_high'] and
                       all(part == other or child['lambda_low'] > peer['lambda_high']
                           for other, peer in children.items())]
            status = 'strict_first' if len(winners) == 1 else 'overlapping_or_non_improving'
            best = winners[0] if len(winners) == 1 else None
        truth.append(dict(base=base['state_id'], cohort=base['cohort'],
                          changed=list(factors), status=status, best=best,
                          children={part: child['state_id'] if child else None
                                    for part, child in children.items()}))
    return truth


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def snapshot(base, out):
    """Audit the exact outcomes used in this snapshot and freeze their graph rows."""
    root = base / 'v2'
    code = root / 'code'
    sys.path.insert(0, str(code / 'assemble_v2'))
    from assemble import FEATURE_OPTIONS, new_sample
    from rlc_features import graph_schema, QUANTITIES

    for name in ('identity.json', 'pilot_verified.json', 'pilot_graph_verified.json'):
        if not (root / 'results' / name).is_file():
            raise ValueError(f'Missing V2 identity/Pilot gate: {name}')
    old_path = code / 'data' / 'old_confirmed_24_graphs.npz'
    original = read_json(code / 'data' / 'old_confirmed_24.json')
    protocol = read_json(code / 'data' / 'protocol.json')
    with np.load(old_path, allow_pickle=False) as f:
        old = {key: f[key].copy() for key in f.files}
    if (len(original) != 24 or len(old['sample_id']) != 24 or
            set(map(str, old['physical_hash'])) !=
            {str(x['physical_hash']) for x in original} or
            not np.all(old['label_tier'] == 'confirmed')):
        raise ValueError('Original 24 graphs and labels disagree')
    meta = graph_schema()
    edge = meta['edge_index']
    edge = edge[:, np.all(edge < len(QUANTITIES) + len(COMPONENTS), axis=0)]
    for key, expected in (('quantity_names', meta['quantity_names']),
                          ('mechanism_names', COMPONENTS),
                          ('quantity_feature_names', meta['quantity_feature_names']),
                          ('mechanism_feature_names', meta['mechanism_feature_names']),
                          ('edge_index', edge),
                          ('quantity_edge_index', meta['quantity_edge_index'])):
        if key not in old or not np.array_equal(old[key], expected):
            raise ValueError(f'Frozen graph schema disagrees: {key}')
    files = sorted((root / 'results' / 'outcomes').glob('*.json'))
    outcomes = [read_json(p) for p in files]
    confirmed = [(p, o) for p, o in zip(files, outcomes) if o.get('status') == 'confirmed']
    if not any(o.get('state_id') == 'N0001' for _, o in confirmed):
        raise ValueError('N0001 Pilot confirmed outcome missing')
    rows, good, provenance = [], [], []
    seen = set(map(str, old['physical_hash']))
    for path, outcome in confirmed:
        row, sources = new_sample(outcome, root, protocol['nominal'],
                                  protocol['observation'], FEATURE_OPTIONS)
        key = str(row['physical_hash'])
        if key in seen:
            raise ValueError(f'Duplicate physical state: {outcome["state_id"]}')
        seen.add(key)
        for field in FIELDS:
            if field not in old or np.asarray(row[field]).shape != old[field].shape[1:]:
                raise ValueError(f'Incompatible {field}: {outcome["state_id"]}')
        rows.append(row)
        good.append(outcome)
        provenance.append(dict(state=outcome['state_id'], outcome_sha256=sha(path),
                               observation=sources['observation'], endpoints=sources['endpoints']))
    if len(rows) < 1:
        raise ValueError('No newly confirmed V2 samples')
    data = {name: np.concatenate((old[name], np.asarray([r[name] for r in rows])))
            for name in FIELDS}
    for name in ('edge_index', 'quantity_edge_index', 'quantity_names',
                 'mechanism_names', 'quantity_feature_names', 'mechanism_feature_names'):
        data[name] = old[name]
    data['state_id'] = np.asarray(['OLD_' + str(i) for i in range(24)] +
                                  [o['state_id'] for o in good])
    if len(set(map(str, data['sample_id']))) != len(data['sample_id']):
        raise ValueError('Duplicate sample_id')
    if set(map(str, data['partition'])) != {'train', 'val', 'test'}:
        raise ValueError('Expected all three frozen partitions')
    for name in ('Xq', 'Xm', 'C', 'Xq_virtual', 'Xm_virtual', 'C_virtual',
                 'Y_lower', 'Y_upper', 'Y_midpoint'):
        if not np.isfinite(data[name]).all():
            raise ValueError(f'Nonfinite {name}')
    if not np.all((data['Y_lower'] <= data['Y_midpoint']) &
                  (data['Y_midpoint'] <= data['Y_upper'])):
        raise ValueError('Y interval inconsistent')
    if not np.all(np.asarray(data['virtual_mask']).astype(int) == data['virtual_mask']):
        raise ValueError('Invalid virtual mask')
    truth = restored_truth(good)
    np.savez_compressed(out / 'snapshot.npz', **data)
    write_json(out / 'restoration_truth.json', truth)
    manifest = dict(schema='case2_y_trial_snapshot_v1', sample_count=len(data['sample_id']),
                    original_24=24, new_confirmed=len(good),
                    partitions=dict(Counter(map(str, data['partition']))),
                    snapshot_sha256=sha(out / 'snapshot.npz'), old_graph_sha256=sha(old_path),
                    extractor_sha256=sha(code / 'assemble_v2' / 'rlc_features.py'),
                    identity_sha256=sha(root / 'results' / 'identity.json'),
                    protocol_sha256=sha(code / 'data' / 'protocol.json'),
                    provenance=provenance,
                    note='Frozen read-only point-in-time snapshot; formal 300+ gate remains pending')
    write_json(out / 'snapshot_manifest.json', manifest)
    return data, truth, manifest


def evaluate(y, lo, hi, pred):
    error = np.asarray(pred) - y
    distance = np.maximum.reduce((lo - pred, np.zeros(len(y)), pred - hi))
    return dict(n=len(y), MAE=float(np.mean(np.abs(error))),
                RMSE=float(np.sqrt(np.mean(error * error))),
                interval_MAE=float(np.mean(distance)))


def normalized(data, train):
    result, scalers = {}, {}
    for key in ('Xq', 'Xm', 'C'):
        x = np.asarray(data[key], dtype=np.float64)
        mean, scale = x[train].mean(0), x[train].std(0)
        scale = np.where(scale > 1e-6, scale, 1.0)
        result[key] = ((x - mean) / scale).astype(np.float32)
        virtual_key = key + '_virtual'
        result[virtual_key] = ((data[virtual_key] - mean) / scale).astype(np.float32)
        scalers[key + '_mean'], scalers[key + '_scale'] = mean, scale
    return result, scalers


def adjacency(n, edge, identity=False):
    a = np.eye(n, dtype=np.float32)
    if not identity:
        edge = np.asarray(edge, dtype=np.int64)
        if edge.ndim != 2 or edge.shape[0] != 2 or not edge.size or edge.min() < 0 or edge.max() >= n:
            raise ValueError('Invalid graph adjacency')
        a[edge[1], edge[0]] = 1
    return a / a.sum(1, keepdims=True)


def network_model(kind, q_width, m_width, c_width, nq, nm, edge, q_edge):
    import torch
    from torch import nn

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.kind = kind
            self.nq, self.nm = nq, (0 if kind == 'NoMechanism' else nm)
            self.c_width = 5 if kind == 'NoMechanism' else c_width
            if kind == 'MLP':
                self.head = nn.Sequential(nn.Linear(nq * q_width + nm * m_width + c_width, 64),
                                          nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
            else:
                self.quantity = nn.Linear(q_width, 32)
                if self.nm:
                    self.mechanism = nn.Linear(m_width, 32)
                self.message = nn.Linear(32, 32)
                self.head = nn.Sequential(nn.Linear((self.nq + self.nm) * 32 + self.c_width, 32),
                                          nn.ReLU(), nn.Linear(32, 1))
            edges = q_edge if kind == 'NoMechanism' else edge
            a = adjacency(self.nq + self.nm, edges, identity=(kind == 'Identity'))
            self.register_buffer('adj', torch.from_numpy(a))

        def forward(self, q, m, c):
            if self.kind == 'MLP':
                return self.head(torch.cat((q.flatten(1), m.flatten(1), c), 1)).squeeze(-1)
            h = self.quantity(q).relu()
            if self.nm:
                h = torch.cat((h, self.mechanism(m).relu()), 1)
            h = (h + self.message(self.adj @ h)).relu()
            return self.head(torch.cat((h.flatten(1), c[:, :self.c_width]), 1)).squeeze(-1)

    return Model()


def train_network(kind, data, norm, train, val, args, out):
    import torch

    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    q, m, c = (torch.from_numpy(norm[k]) for k in ('Xq', 'Xm', 'C'))
    y = torch.from_numpy(np.asarray(data['Y_midpoint'], dtype=np.float32))
    model = network_model(kind, q.shape[2], m.shape[2], c.shape[1], q.shape[1], m.shape[1],
                          data['edge_index'], data['quantity_edge_index'])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_ids = torch.tensor(train, dtype=torch.int64)
    best, best_epoch, patience = float('inf'), 0, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for idx in train_ids[torch.randperm(len(train_ids), generator=rng)].split(args.batch_size):
            estimate = model(q[idx], m[idx], c[idx])
            loss = (estimate - y[idx]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite training loss: {kind}')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            prediction = model(q[val], m[val], c[val]).numpy()
        score = evaluate(data['Y_midpoint'][val], data['Y_lower'][val],
                         data['Y_upper'][val], prediction)['MAE']
        history.append(dict(epoch=epoch, val_MAE=score))
        if score < best - 1e-8:
            best, best_epoch, patience = score, epoch, 0
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        if patience >= args.patience:
            break
    model.load_state_dict(weights)
    model.eval()
    with torch.no_grad():
        pred = model(q, m, c).numpy().astype(float)
        virtual = np.full((len(y), len(COMPONENTS)), np.nan)
        for j in range(len(COMPONENTS)):
            idx = np.flatnonzero(np.asarray(data['virtual_mask'][:, j], dtype=bool))
            if len(idx):
                vq = torch.from_numpy(norm['Xq_virtual'][idx, j])
                vm = torch.from_numpy(norm['Xm_virtual'][idx, j])
                vc = torch.from_numpy(norm['C_virtual'][idx, j])
                virtual[idx, j] = model(vq, vm, vc).numpy()
    torch.save(dict(kind=kind, state_dict=weights, best_epoch=best_epoch,
                    feature_scales='normalization.npz', schema='case2_y_trial_model_v1'),
               out / (kind + '.pt'))
    write_json(out / (kind + '_history.json'), history)
    return pred, virtual, dict(best_epoch=best_epoch, val_MAE=best,
                               parameters=sum(p.numel() for p in model.parameters()))


def ridge_predict(x, y, train, val):
    mean, scale = x[train].mean(0), x[train].std(0)
    z = np.column_stack((np.ones(len(x)), (x - mean) / np.where(scale > 1e-8, scale, 1)))
    penalty = np.eye(z.shape[1]); penalty[0, 0] = 0
    best = None
    for alpha in (1e-6, 1e-4, .01, .1, 1, 10, 100):
        beta = np.linalg.solve(z[train].T @ z[train] + alpha * penalty,
                               z[train].T @ y[train])
        err = float(np.mean(np.abs(z[val] @ beta - y[val])))
        if best is None or err < best[0]:
            best = (err, alpha, beta)
    return z @ best[2], dict(val_MAE=best[0], alpha=best[1])


def baselines(data, train, val):
    q, c, y = data['Xq'], data['C'], data['Y_midpoint']
    names = list(map(str, data['quantity_names']))
    def means(*items):
        return np.stack([q[:, names.index(name), 0] for name in items], axis=1)
    volt = means('V1', 'V2')
    power = means('Pref1', 'Pref2')
    imax = c[:, 2:4]
    if np.any(volt <= 0) or np.any(imax <= 0):
        raise ValueError('Positive observed voltage/current limits required')
    features = {
        'SmallVariablesRidge': np.column_stack((volt, power, imax)),
        'UtilizationRidge': np.max(power / (volt * imax), axis=1, keepdims=True),
        'VoltageDropRidge': means('Vbus1', 'Vbus2') - volt,
    }
    result = {'Mean': (np.full(len(y), float(np.mean(y[train]))),
                       {'train_mean': float(np.mean(y[train]))})}
    for kind, x in features.items():
        result[kind] = ridge_predict(x.astype(float), y.astype(float), train, val)
    return result


def repair_metrics(truth, data, virtual, test):
    """Rank candidate repairs using only base observations and virtual inputs."""
    index = {str(s): i for i, s in enumerate(data['state_id'])}
    test_set = set(map(int, test))
    groups, skipped = [], Counter()
    for item in truth:
        if item['cohort'] != 'test':
            continue
        if item['status'] != 'strict_first':
            skipped[item['status']] += 1
            continue
        if item['base'] not in index:
            skipped['missing_base'] += 1; continue
        i = index[item['base']]
        changes = list(item['changed'])
        children = item['children']
        if (i not in test_set or any(child not in index or index[child] not in test_set
                                    for child in children.values())):
            skipped['split_or_child_missing'] += 1; continue
        choices = [COMPONENTS.index(k) for k in changes]
        if not all(bool(data['virtual_mask'][i, j]) and np.isfinite(virtual[i, j])
                   for j in choices):
            skipped['virtual_input_unavailable'] += 1; continue
        # Smaller Y means greater simulated supply margin after restoration.
        ranked = sorted(changes, key=lambda k: (virtual[i, COMPONENTS.index(k)], k))
        groups.append(dict(base=item['base'], changed=changes, actual_best=item['best'],
                           predicted_best=ranked[0], rank=ranked.index(item['best']) + 1,
                           predicted_repaired_Y={k: float(virtual[i, COMPONENTS.index(k)])
                                                 for k in changes}))
    count = len(groups)
    triples = sum(len(g['changed']) == 3 for g in groups)
    # The frozen ranking policy needs 20 strict groups, including 5 triples.
    ready = count >= 20 and triples >= 5
    return dict(status='RESEARCH_READY' if ready else 'PRELIMINARY_INSUFFICIENT_TEST_EVIDENCE',
                minimum_strict=20, minimum_strict_triples=5,
                strict_test_groups=sum(x['cohort'] == 'test' and x['status'] == 'strict_first'
                                       for x in truth),
                evaluable_test_groups=count, skipped=dict(skipped),
                top1_accuracy=(sum(g['rank'] == 1 for g in groups) / count if count else None),
                MRR=(sum(1 / g['rank'] for g in groups) / count if count else None),
                triple_groups=triples, groups=groups)


def run(args):
    import torch
    if args.output.exists():
        raise ValueError(f'Choose a new output directory: {args.output}')
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1:
        raise ValueError('Training options must be positive')
    args.output.mkdir(parents=True)
    torch.set_num_threads(args.threads)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    data, truth, manifest = snapshot(args.base, args.output)
    partitions = np.asarray(data['partition']).astype(str)
    train, val, test = (np.flatnonzero(partitions == k)
                        for k in ('train', 'val', 'test'))
    if min(len(train), len(val), len(test)) < 1:
        raise ValueError('Empty frozen split')
    # No test labels participate in normalization, fitting or checkpoint selection.
    norm, scalers = normalized(data, train)
    np.savez_compressed(args.output / 'normalization.npz', **scalers)
    outputs = {}
    for kind, (pred, info) in baselines(data, train, val).items():
        outputs[kind] = dict(pred=pred, virtual=None, training=info)
    for kind in NETWORKS:
        print(f'Training {kind} on {len(train)} samples...', flush=True)
        pred, virtual, info = train_network(kind, data, norm, train, val, args, args.output)
        outputs[kind] = dict(pred=pred, virtual=virtual, training=info)
    rows, summary = [], {}
    for kind, item in outputs.items():
        p = item['pred']
        scores = {split: evaluate(data['Y_midpoint'][idx], data['Y_lower'][idx],
                                  data['Y_upper'][idx], p[idx])
                  for split, idx in (('val', val), ('test', test))}
        summary[kind] = dict(scores=scores, training=item['training'])
        if item['virtual'] is not None:
            summary[kind]['restoration'] = repair_metrics(truth, data, item['virtual'], test)
        for i in test:
            rows.append(dict(model=kind, state_id=str(data['state_id'][i]),
                             sample_id=str(data['sample_id'][i]), partition='test',
                             Y=float(data['Y_midpoint'][i]), Y_lower=float(data['Y_lower'][i]),
                             Y_upper=float(data['Y_upper'][i]), prediction=float(p[i])))
    with (args.output / 'test_predictions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    write_json(args.output / 'summary.json', dict(schema='case2_y_trial_results_v1',
               snapshot_sha256=manifest['snapshot_sha256'],
               partitions=manifest['partitions'], models=summary,
               caution='Development snapshot; formal 300+ gate pending. Repair scores apply only '
                       'to strict held-out groups with all virtual inputs available.'))
    print(json.dumps({kind: dict(test=item['scores']['test'],
                                 repair={k: item['restoration'][k] for k in
                                         ('status', 'evaluable_test_groups', 'top1_accuracy', 'MRR')}
                                 if 'restoration' in item else None)
                      for kind, item in summary.items()}, ensure_ascii=False, indent=2))
    print(f'Output: {args.output}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=Path('D:/HWC'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=1)
    run(p.parse_args())
