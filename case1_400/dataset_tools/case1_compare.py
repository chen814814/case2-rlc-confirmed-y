"""Compare four single-Y models on a frozen Case 1 bulk dataset."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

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
        raise ValueError("Recovery CSV does not cover the 400 primary configurations")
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
    labels = dict(ids=ids, lo=np.array(lo), hi=np.array(hi), y=np.array(midpoint),
                  categories=np.array(categories), targets=np.array(targets), families=families,
                  split=np.array([split[family] for family in families]))
    return data, labels, split


def errors(prediction, lower, upper, midpoint):
    distance = np.maximum(0, np.maximum(lower - prediction, prediction - upper))
    return {"Y_interval_MAE": float(distance.mean()),
            "Y_midpoint_MAE": float(np.abs(prediction - midpoint).mean())}


def hit_rate(correct, mask):
    n = int(mask.sum())
    hits = int(correct[mask].sum())
    return {"n": n, "hits": hits, "top1": hits / n if n else None}


def compare(source, output, epochs, threads):
    import torch
    from .case1_models import Regressor, interval_loss

    torch.set_num_threads(threads)
    data, labels, split = load_data(source)
    train, val, test = (np.flatnonzero(labels["split"] == s) for s in ("train", "val", "test"))
    if min(map(len, (train, val, test))) == 0:
        raise ValueError("At least one accepted Y sample is needed in each frozen partition")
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
              test_state_ids=[labels["ids"][i] for i in test]))
    q, m = data["Xq"], data["Xm"]
    qmean, mmean = q[train].mean(axis=0), m[train].mean(axis=0)
    qstd, mstd = q[train].std(axis=0), m[train].std(axis=0)
    qstd, mstd = np.where(qstd > 1e-6, qstd, 1), np.where(mstd > 1e-6, mstd, 1)

    def tensor(array):
        return torch.as_tensor(array, dtype=torch.float32)

    inputs = (tensor((q - qmean) / qstd), tensor((m - mmean) / mstd), tensor(data["C"]))
    # A virtual restoration zeros only the selected equation residual in
    # physical units. All measured quantities and other descriptors stay fixed.
    virtual = []
    for component in range(2):
        restored = m[test].copy()
        restored[:, component, 0] = 0
        virtual.append((inputs[0][test], tensor((restored - mmean) / mstd), inputs[2][test]))
    lo, hi, ym = (labels[key] for key in ("lo", "hi", "y"))
    lot, hit = tensor(lo), tensor(hi)
    double_train = (labels["categories"][train] == "double") & (labels["targets"][train] >= 0)
    winners = labels["targets"][train]
    counts = Counter(winners[double_train].tolist())
    weights = np.ones(len(train))
    if len(counts) > 1:
        weights[double_train] = [sum(counts.values()) / (len(counts) * counts[key])
                                 for key in winners[double_train]]
    weights /= weights.sum()
    strict_test = labels["targets"][test] >= 0
    records = []
    for seed in SEEDS:
        for kind, name in ARMS.items():
            cache = output / f"{name}_seed{seed}.json"
            if cache.is_file():
                records.append(read(cache))
                print(f"Reused {name} seed {seed}", flush=True)
                continue
            print(f"Training {name} seed {seed} on {len(train)} configurations", flush=True)
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = Regressor(data, kind)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-4)
            balance = kind == "BalancedMechanismGNN" and not np.allclose(weights, weights[0])
            best = (float("inf"), float("inf"))
            for epoch in range(1, epochs + 1):
                model.train()
                order = rng.choice(train, len(train), replace=True, p=weights) if balance else rng.permutation(train)
                for start in range(0, len(order), 16):
                    idx = order[start:start + 16]
                    pred = model(*(value[idx] for value in inputs))
                    loss = interval_loss(pred, lot[idx], hit[idx], torch.ones_like(pred))
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    pred = model(*(value[val] for value in inputs)).numpy()
                e = errors(pred, lo[val], hi[val], ym[val])
                score = (e["Y_midpoint_MAE"], e["Y_interval_MAE"])
                if not np.isfinite(score).all():
                    raise ValueError(f"Nonfinite validation loss for {name}, seed {seed}")
                if score < best:
                    best, best_epoch = score, epoch
                    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            model.load_state_dict(state)
            with torch.no_grad():
                pred = model(*(value[test] for value in inputs)).numpy()
                candidate_y = np.stack([model(*arm).numpy() for arm in virtual], axis=1)
            if not np.isfinite(pred).all() or not np.isfinite(candidate_y).all():
                raise ValueError(f"Nonfinite test prediction for {name}, seed {seed}")
            ties = np.isclose(candidate_y[:, 0], candidate_y[:, 1], rtol=0, atol=1e-9)
            recommendation = candidate_y.argmin(axis=1)
            correct = (recommendation == labels["targets"][test]) & ~ties
            scores = {key: hit_rate(correct, strict_test & (labels["categories"][test] == key))
                      for key in ("single", "double")}
            scores["combined"] = hit_rate(correct, strict_test)
            row = dict(model=name, seed=seed, best_epoch=best_epoch, balanced=balance,
                       Y=errors(pred, lo[test], hi[test], ym[test]), repair=scores,
                       predictions=[dict(configuration=labels["ids"][i], Y=float(pred[j]),
                                         restored_Y=dict(zip(REPAIRS, map(float, candidate_y[j]))),
                                         preferred=REPAIRS[recommendation[j]] if not ties[j] else None)
                                    for j, i in enumerate(test)])
            ckpt = output / f"{name}_seed{seed}.pt"
            temporary = ckpt.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(ckpt)
            save_json(cache, row)
            records.append(row)

    models = {}
    for name in ARMS.values():
        rows = [row for row in records if row["model"] == name]
        y = {key: float(np.mean([row["Y"][key] for row in rows]))
             for key in ("Y_interval_MAE", "Y_midpoint_MAE")}
        repair = {}
        for key in ("single", "double", "combined"):
            hits = sum(row["repair"][key]["hits"] for row in rows)
            n = sum(row["repair"][key]["n"] for row in rows)
            repair[key] = dict(n_per_seed=rows[0]["repair"][key]["n"], hits=hits, scored=n,
                               top1=hits / n if n else None)
        models[name] = dict(**y, repair=repair)
    summary = dict(status="COMPLETE", planned_states=400,
                   accepted_states=dict(Counter(labels["split"])),
                   test_scored_per_seed=models["MLP"]["repair"]["combined"]["n_per_seed"],
                   seeds=list(SEEDS), models=models,
                   training_target="interval Y only",
                   single_truth="injected component identity",
                   double_truth="strict winner from physically restored simulations",
                   ranking_input="observed baseline graph with one equation residual neutralized per candidate")
    save_json(output / "comparison.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("Epochs and threads must be positive")
    compare(args.source, args.output, args.epochs, args.threads)


if __name__ == "__main__":
    main()
