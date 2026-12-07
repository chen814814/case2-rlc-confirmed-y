"""Compare four single-Y models on a frozen Case 1 bulk dataset."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .case1_bulk import load_manifest, read
from .pipeline import family_split


SEEDS = (52, 53, 54, 55, 56)
ARMS = {"MLP": "MLP", "QuantityGNN": "QGNN",
        "MechanismGNN": "MGNN", "BalancedMechanismGNN": "BMGNN"}
COMPONENT = {"Rs": 0, "Cdc": 1, "restore_line_damping": 0, "restore_bus_capacitance": 1}
REPAIRS = ("Rs", "Cdc")


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_data(source):
    manifest = load_manifest(source)
    quality = read(source / "labels_and_quality.json")
    split = family_split(manifest["config"]["configurations"])
    with (source / "case1_recovery_labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        labels = {row["configuration_id"]: row for row in csv.DictReader(stream)}
    if set(labels) != manifest["config"]["primary"].keys():
        raise ValueError("Recovery CSV does not cover the 200 primary configurations")
    with np.load(source / "case1_static.npz", allow_pickle=False) as raw:
        if (str(raw["manifest_id"].item()) != manifest["manifest_id"]
                or quality["manifest_id"] != manifest["manifest_id"]
                or str(raw["execution_fingerprint"].item()) != quality["execution_fingerprints"]["case1"]
                or raw["Y_names"].tolist() != ["Y"]
                or raw["mechanism_names"].tolist() != ["line_transfer", "capacitance_support", "constant_power"]):
            raise ValueError("Mismatched export, model identity, or input schema")
        keep = raw["Y_mask"].reshape(-1).astype(bool)
        if not np.allclose(raw["multiplier"][keep], 1):
            raise ValueError("Expected independent baseline inputs at lambda=1")
        conf = raw["configuration_id"]
        q, m, edges = raw["Xq"], raw["Xm"], raw["edge_index"]
        stored_y, stored_families = raw["Y"].reshape(-1), raw["family_id"]
        stored_splits = raw["split"]
        virtual_index = {cid: i for i, cid in enumerate(raw["virtual_configuration_id"])}
        q_virtual, m_virtual, virtual_mask = (raw[k] for k in ("Xq_virtual", "Xm_virtual", "virtual_mask"))
        keep &= np.isin(conf, list(labels))

    ids = sorted(set(conf[keep].tolist()))
    if set(ids) != {cid for cid, row in labels.items() if row["training_ready"] == "True"}:
        raise ValueError("Recovery CSV and accepted NPZ configurations differ")
    xq, xm, lo, hi, midpoint, categories, targets, families = [], [], [], [], [], [], [], []
    for cid in ids:
        matches = keep & (conf == cid)
        row = labels[cid]
        a, b, y = map(float, (row["lambda_lower"], row["lambda_upper"], row["y"]))
        if not 1 <= a < b or not np.isclose(y, 2 / (a + b)) or not np.allclose(stored_y[matches], y):
            raise ValueError(f"Invalid supply boundary for {cid}")
        family = row["family_id"]
        if not (np.all(stored_families[matches] == family) and np.all(stored_splits[matches] == split[family])):
            raise ValueError(f"Conflicting family for {cid}")
        for key in ("restore_line_damping_id", "restore_bus_capacitance_id"):
            child = row[key]
            if child and any(c["family_id"] != family for c in manifest["config"]["configurations"]
                             if c["id"] == child):
                raise ValueError(f"Cross-family repair control for {cid}")
        xq.append(q[matches].mean(axis=0)[:, None])
        xm.append(m[matches].mean(axis=0))
        lo.append(1 / b); hi.append(1 / a); midpoint.append(y)
        categories.append("double" if row["fault"] == "dual" else "single")
        targets.append(COMPONENT.get(row["strict_preferred_repair"] or row["injected_component"], -1))
        families.append(family)
    if not ids:
        raise ValueError("No accepted Y labels available")
    xq, xm = np.asarray(xq), np.asarray(xm)
    if xq.shape[1:] != (6, 1) or xm.shape[1:] != (3, 3) or not np.isfinite(xq).all() or not np.isfinite(xm).all():
        raise ValueError("Invalid Case 1 feature arrays")

    # Quantity-only graph connects measurements sharing a physical mechanism.
    quantity_edges = set()
    for node in range(6, 9):
        neighbours = edges[0, edges[1] == node]
        quantity_edges.update((int(a), int(b)) for a in neighbours for b in neighbours if a != b)
    data = dict(Xq=xq, Xm=xm, C=np.empty((len(ids), 0)),
                edge_index=edges, quantity_edge_index=np.asarray(sorted(quantity_edges)).T)
    positions = [virtual_index[cid] for cid in ids]
    data.update(Xq_virtual=q_virtual[positions, :, :, None], Xm_virtual=m_virtual[positions],
                C_virtual=np.empty((len(ids), len(REPAIRS), 0)), virtual_mask=virtual_mask[positions],
                Y_lower=np.array(lo), Y_upper=np.array(hi), Y_midpoint=np.array(midpoint),
                confidence=np.ones(len(ids)), physical_hash=np.asarray(ids))
    labels = dict(ids=ids, lo=np.array(lo), hi=np.array(hi), y=np.array(midpoint),
                  categories=np.array(categories), targets=np.array(targets), families=families,
                  split=np.array([split[family] for family in families]))
    return data, labels, split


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


def train_model(kind, data, tensors, virtual_tensors, train, val, test,
                probability, balance, args, seed, directory):
    import torch
    from .case1_models import Regressor, interval_loss

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Regressor(data, kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    lower = torch.from_numpy(data['Y_lower'].astype(np.float32))
    upper = torch.from_numpy(data['Y_upper'].astype(np.float32))
    counts = Counter(map(str, data['physical_hash'][train]))
    config_weight = np.array([1 / counts[str(data['physical_hash'][i])] for i in train])
    weights = torch.zeros(len(lower), dtype=torch.float32)
    weights[train] = torch.from_numpy(
        (config_weight / config_weight.mean() * data['confidence'][train]).astype(np.float32))
    weighted = kind == 'BalancedMechanismGNN' and balance['active']
    history = []
    best = (float('inf'), float('inf'))
    saved = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = (rng.choice(train, size=len(train), replace=True, p=probability)
                 if weighted else rng.permutation(train))
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            prediction = model(*(x[idx] for x in tensors))
            loss = interval_loss(prediction, lower[idx], upper[idx], weights[idx])
            if not bool(torch.isfinite(loss)):
                raise ValueError(f'Nonfinite loss for {kind}, seed {seed}, epoch {epoch}')
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_prediction = model(*(x[val] for x in tensors)).numpy()
        metrics = evaluate(data["Y_midpoint"][val], data["Y_lower"][val], data["Y_upper"][val], val_prediction)
        if not np.isfinite([metrics['MAE'], metrics['interval_MAE']]).all():
            raise ValueError(f'Nonfinite validation prediction for {kind}, seed {seed}')
        history.append(dict(epoch=epoch, **metrics))
        score = (metrics['MAE'], metrics['interval_MAE'])
        if score < best:
            best, best_epoch = score, epoch
            saved = {key: value.detach().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(saved)
    model.eval()
    with torch.no_grad():
        base = model(*(x[test] for x in tensors)).numpy().astype(float)
        virtual = model(*(x[test].flatten(0, 1) for x in virtual_tensors))
        virtual = virtual.reshape(len(test), data["virtual_mask"].shape[1]).numpy().astype(float)
    if not np.isfinite(base).all() or not np.isfinite(virtual[data['virtual_mask'][test].astype(bool)]).all():
        raise ValueError(f'Nonfinite test prediction for {kind}, seed {seed}')
    virtual[~data['virtual_mask'][test].astype(bool)] = np.nan
    torch.save(dict(state_dict=saved, architecture=kind, seed=seed, best_epoch=best_epoch,
                    validation_MAE=best[0], snapshot_sha256=args.snapshot_sha256),
               directory / (kind + '.pt'))
    save_json(directory / (kind + '_history.json'), history)
    return base, virtual, dict(best_epoch=best_epoch, epochs_ran=len(history),
                              validation_MAE=best[0], validation_interval_MAE=best[1],
                              parameters=sum(param.numel() for param in model.parameters()),
                              resampled=weighted)

def score(data, labels, test, base, virtual):
    kinds = labels["categories"][test]
    targets = labels["targets"][test]
    valid = data["virtual_mask"][test].all(axis=1) & (targets >= 0)
    orders = []
    correct = []
    for index, sample in enumerate(test):
        # Case2 uses component names as its deterministic tie-break.
        available = [part for part in range(len(REPAIRS)) if np.isfinite(virtual[index, part])]
        order = sorted(available, key=lambda part: (virtual[index, part], REPAIRS[part]))
        correct.append(bool(order and order[0] == targets[index]))
        for rank, part in enumerate(order, 1):
            orders.append(dict(configuration=labels["ids"][sample], rank=rank, component=REPAIRS[part],
                               predicted_Y=float(base[index]), predicted_repaired_Y=float(virtual[index, part]),
                               predicted_improvement=float(base[index] - virtual[index, part]),
                               kind=kinds[index], true_best=REPAIRS[targets[index]] if valid[index] else ""))
    correct = np.asarray(correct)
    repair = {}
    for kind, mask in (("single", valid & (kinds == "single")),
                       ("multiple", valid & (kinds == "double")), ("combined", valid)):
        n = int(mask.sum())
        hits = int(correct[mask].sum())
        repair[kind] = dict(n=n, hits=hits, top1=hits / n if n else None)
    y = evaluate(data["Y_midpoint"][test], data["Y_lower"][test], data["Y_upper"][test], base)
    return dict(Y=y, repair=repair, orders=orders)


def comparison(source, output, epochs, threads):
    import torch

    torch.set_num_threads(threads)
    data, labels, split = load_data(source)
    train, val, test = (np.flatnonzero(labels["split"] == name) for name in ("train", "val", "test"))
    if min(map(len, (train, val, test))) == 0:
        raise ValueError("At least one accepted Y sample is needed per frozen partition")

    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "data_sha256": file_hash(source / "case1_static.npz"),
        "labels_sha256": file_hash(source / "case1_recovery_labels.csv"),
        "manifest_sha256": file_hash(source / "manifest.json"),
        "model_sha256": file_hash(Path(__file__).with_name("case1_models.py")),
        "trainer_sha256": file_hash(Path(__file__)),
        "epochs": epochs, "threads": threads, "seeds": list(SEEDS), "torch": torch.__version__,
    }
    config = output / "training_config.json"
    if config.is_file() and read(config) != identity:
        raise ValueError("Training input or settings changed; choose a new comparison output directory")
    save_json(config, identity)
    save_json(output / "split_audit.json", dict(assignments=split,
              families=dict(Counter(split.values())), accepted_states=dict(Counter(labels["split"])),
              test_state_ids=[labels["ids"][i] for i in test],
              test_virtual_eligible=int(data["virtual_mask"][test].all(axis=1).sum())))

    norm, scalers = normalized(data, train)
    np.savez_compressed(output / "normalization.npz", **scalers)
    keys = ("Xq", "Xm", "C")
    tensors = tuple(torch.from_numpy(norm[key]) for key in keys)
    virtual_tensors = tuple(torch.from_numpy(norm[key + "_virtual"]) for key in keys)
    strict_train = (labels["categories"][train] == "double") & (labels["targets"][train] >= 0)
    winners = labels["targets"][train]
    counts = Counter(winners[strict_train].tolist())
    weights = np.ones(len(train))
    if len(counts) > 1:
        weights[strict_train] = [sum(counts.values()) / (len(counts) * counts[tag])
                                 for tag in winners[strict_train]]
    balance = dict(active=bool(np.ptp(weights) > 1e-12),
                   training_winner_classes={REPAIRS[k]: v for k, v in counts.items()})
    probability = weights / weights.sum()
    args = SimpleNamespace(epochs=epochs, batch_size=16, lr=.001, snapshot_sha256=identity["data_sha256"])
    rows = []
    for seed in SEEDS:
        directory = output / f"seed_{seed}"
        directory.mkdir(exist_ok=True)
        for kind, name in ARMS.items():
            cache = directory / f"{kind}_result.json"
            if cache.is_file() and (directory / f"{kind}.pt").is_file():
                rows.append(read(cache))
                continue
            print(f"Seed {seed}: {name} on {len(train)} samples ({epochs} epochs)", flush=True)
            base, virtual, fit = train_model(kind, data, tensors, virtual_tensors, train, val, test,
                                             probability, balance, args, seed, directory)
            row = dict(model=name, seed=seed, training=fit, **score(data, labels, test, base, virtual))
            save_json(cache, row)
            rows.append(row)
    drop = data["Xq"][:, 0, 0] - data["Xq"][:, 1, 0]
    drop_virtual = data["Xq_virtual"][test, :, 0, 0] - data["Xq_virtual"][test, :, 1, 0]
    pred, fitted = ridge_predict(np.r_[drop, drop_virtual.ravel()][:, None], data["Y_midpoint"], train, val)
    virtual = pred[len(drop):].reshape(len(test), len(REPAIRS))
    virtual[~data["virtual_mask"][test]] = np.nan
    rows.append(dict(model="VoltageDropRidge", seed=None, training=fitted,
                     **score(data, labels, test, pred[test], virtual)))

    predictions = [dict(model=row["model"], seed=row["seed"], **item)
                   for row in rows for item in row["orders"]]
    if predictions:
        with (output / "repair_orders.csv").open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(predictions[0]))
            writer.writeheader()
            writer.writerows(predictions)
    models = {}
    for name in dict.fromkeys(row["model"] for row in rows):
        runs = [row for row in rows if row["model"] == name]
        y = {}
        for key in ("interval_MAE", "MAE"):
            values = [row["Y"][key] for row in runs]
            y["interval_MAE" if key == "interval_MAE" else "midpoint_MAE"] = dict(
                mean=float(np.mean(values)), std=float(np.std(values, ddof=1)) if len(values) > 1 else 0.)
        repair = {}
        for kind in ("single", "multiple", "combined"):
            entries = [row["repair"][kind] for row in runs]
            hits, n = sum(x["hits"] for x in entries), sum(x["n"] for x in entries)
            repair[kind] = dict(n_per_seed=entries[0]["n"], hits_by_seed=[x["hits"] for x in entries],
                                hits=hits, scored=n, top1=hits / n if n else None)
        models[name] = dict(**y, repair=repair)
    summary = dict(status="COMPLETE", planned_states=200, accepted_states=dict(Counter(labels["split"])),
                   seeds=list(SEEDS), epochs=epochs, models=models, balancing=balance,
                   training_target="weighted interval Y only",
                   checkpoint_rule="minimum validation midpoint MAE, interval MAE breaks ties",
                   single_truth="injected component identity proxy",
                   multiple_truth="strict winner from independent restored simulations",
                   ranking_input="shared nominal-component replay inferred from the observed single-bus traces")
    save_json(output / "comparison.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("Epochs and threads must be positive")
    comparison(args.source, args.output, args.epochs, args.threads)


if __name__ == "__main__":
    main()
