"""Audit a frozen live V2 snapshot and compare four original Case2 models.

No MATLAB invocation and no writes to the simulation campaign. Input features
come only from the independent observation recordings. All endpoint traces
are checked by the frozen V2 assembler and used only as Y provenance.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

MODELS = ("MLP", "QuantityGNN", "MechanismGNN", "BalancedMechanismGNN")
ALIASES = dict(zip(MODELS, ("MLP", "QGNN", "MGNN", "BMGNN")))
PARTS = ("Rf1", "Lf1", "Cf1", "Rf2", "Lf2", "Cf2")
FALLBACK_RANKING_SHA256 = "686d3715ee3621b4b45bbbb2306ab8c6d91c815c30356f2e721328688b1e74af"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def select_ranking_source(base, script):
    """Use frozen campaign ranking, or a pinned analysis-only copy if absent."""
    frozen = base / "v2" / "code" / "assemble_v2" / "ranking.py"
    if frozen.is_file():
        return frozen
    fallback = script.with_name("ranking.py")
    if not fallback.is_file() or digest(fallback) != FALLBACK_RANKING_SHA256:
        raise ValueError("Frozen ranking.py is absent; download the verified analysis_code/ranking.py")
    return fallback


def select_exact_811(merged, confirmed, original_count):
    """Select a maximum-size exact 8:1:1 subset without cross-cohort moves.

    All valid but unselected samples remain accounted for in the audit. Prefer
    complete strict restoration families, then other complete families, then
    sample IDs. This never creates a repair label from incomplete controls.
    """
    from ranking import restored_truth
    partition = np.asarray(merged["partition"]).astype(str)
    by_split = {p: np.flatnonzero(partition == p).tolist() for p in ("train", "val", "test")}
    k = min(len(by_split["train"]) // 8, len(by_split["val"]), len(by_split["test"]))
    if k < 1:
        raise ValueError("Insufficient disjoint samples for exact 8:1:1")
    quotas = dict(train=8 * k, val=k, test=k)
    state_indices = {o["state_id"]: original_count + i for i, o in enumerate(confirmed)}
    groups = restored_truth(confirmed)
    selected = set()
    for name in ("train", "val", "test"):
        quota = quotas[name]
        originals = {i for i in by_split[name] if i < original_count}
        if len(originals) > quota:
            raise ValueError("Cannot retain the original confirmed 24 with exact 8:1:1")
        chosen = set(originals)
        eligible = [g for g in groups if g["cohort"] == name
                    and all(child is not None for child in g["children"].values())]
        eligible.sort(key=lambda g: (g["status"] != "strict_first", len(g["changed"]), g["base"]))
        for group in eligible:
            closure = {state_indices[group["base"]]}
            closure.update(state_indices[child] for child in group["children"].values())
            if len(chosen | closure) <= quota:
                chosen.update(closure)
        remaining = sorted((i for i in by_split[name] if i not in chosen),
                           key=lambda i: str(merged["sample_id"][i]))
        chosen.update(remaining[:quota - len(chosen)])
        if len(chosen) != quota:
            raise ValueError("Cannot fill exact 8:1:1 quota")
        selected.update(chosen)
    return np.array(sorted(selected), dtype=int), quotas


def assign_full_811(merged, confirmed, original_count):
    """Assign every sample and reserve intact restoration comparisons in each holdout."""
    from ranking import restored_truth

    names = ("train", "val", "test")
    original = np.asarray(merged["partition"]).astype(str)
    total = len(original)
    if total < 10 or total % 10:
        raise ValueError("full811 requires a sample count divisible by 10")
    quotas = dict(train=8 * (total // 10), val=total // 10, test=total // 10)
    state_indices = {row["state_id"]: original_count + i for i, row in enumerate(confirmed)}
    groups = []
    for group in restored_truth(confirmed):
        if all(child is not None for child in group["children"].values()):
            closure = {state_indices[group["base"]]}
            closure.update(state_indices[child] for child in group["children"].values())
            groups.append((group["cohort"], group["base"], closure))

    partition = np.full(total, "", dtype="<U5")
    partition[:original_count] = original[:original_count]
    for name in ("val", "test"):
        # Reserve the base and all its measured controls together. Choose
        # groups using factor relationships and IDs, without looking at Y.
        pool = sorted((g for g in groups if g[0] == name), key=lambda g: (-len(g[2]), g[1]))
        remaining = quotas[name] - int(np.sum(partition == name))
        if remaining < 0:
            raise ValueError(f"Original {name} partition exceeds its quota")
        for _, _, closure in pool:
            if any(partition[i] not in ("", name) for i in closure):
                continue
            additions = sorted(i for i in closure if partition[i] == "")
            if len(additions) <= remaining:
                partition[additions] = name
                remaining -= len(additions)

    for name in ("val", "test"):
        remaining = quotas[name] - int(np.sum(partition == name))
        free = np.flatnonzero(partition == "").tolist()
        # Keep the original holdout assignments where the available quota allows.
        free.sort(key=lambda i: (original[i] != name, str(merged["sample_id"][i])))
        partition[free[:remaining]] = name
    partition[partition == ""] = "train"
    if Counter(partition.tolist()) != quotas:
        raise ValueError("Could not assign all samples to the requested quotas")

    # A group spanning partitions is ineligible for rank supervision or scoring.
    # Its individual cases remain eligible for the single-case Y task.
    crossing = sum(len({partition[i] for i in closure}) > 1 for _, _, closure in groups)
    updated = [dict(row, cohort=str(partition[original_count + i]))
               for i, row in enumerate(confirmed)]
    return partition, updated, quotas, crossing


def audit_snapshot(base, output, split_policy="frozen", ranking_source=None, total_samples=None):
    root = base / "v2"
    code = root / "code"
    # Audit the *server's frozen* feature extractor, original graphs and every
    # confirmed endpoint before any training or exclusions are possible.
    ranking_source = ranking_source or select_ranking_source(base, Path(__file__))
    sys.path.insert(0, str(ranking_source.parent))
    sys.path.insert(0, str(code / "assemble_v2"))
    from assemble import FEATURE_OPTIONS, PER_SAMPLE, new_sample
    from rlc_features import COMPONENTS, QUANTITIES, graph_schema

    if tuple(COMPONENTS) != PARTS:
        raise ValueError("Mechanism component order has changed")
    for name in ("identity.json", "pilot_verified.json", "pilot_graph_verified.json"):
        if not (root / "results" / name).is_file():
            raise ValueError("Frozen V2 identity or pilot evidence missing: " + name)
    original_file = code / "data" / "old_confirmed_24_graphs.npz"
    original_manifest = json.loads((code / "data" / "old_confirmed_24.json").read_text(encoding="utf-8-sig"))
    with np.load(original_file, allow_pickle=False) as z:
        old = {key: z[key] for key in z.files}
    if (len(original_manifest) != 24 or len(old["sample_id"]) != 24
            or set(map(str, old["physical_hash"])) != {str(x["physical_hash"]) for x in original_manifest}
            or not np.all(old["label_tier"] == "confirmed")):
        raise ValueError("Original 24 graph/label identities disagree")
    schema = graph_schema()
    edge = schema["edge_index"]
    edge = edge[:, np.all(edge < len(QUANTITIES) + len(COMPONENTS), axis=0)]
    for key, value in (("edge_index", edge), ("quantity_edge_index", schema["quantity_edge_index"]),
                       ("mechanism_names", COMPONENTS), ("quantity_names", schema["quantity_names"]),
                       ("quantity_feature_names", schema["quantity_feature_names"]),
                       ("mechanism_feature_names", schema["mechanism_feature_names"])):
        if key not in old or not np.array_equal(old[key], np.asarray(value)):
            raise ValueError("Original graph schema mismatch: " + key)
    for key in PER_SAMPLE:
        if key not in old or old[key].shape[0] != 24:
            raise ValueError("Missing original sample array: " + key)
    protocol = json.loads((code / "data" / "protocol.json").read_text(encoding="utf-8-sig"))
    # An outcome JSON is published atomically by the dispatcher. Taking this
    # listing once freezes the candidate set while the simulator keeps going.
    files = sorted((root / "results" / "outcomes").glob("*.json"))
    outcomes = [json.loads(path.read_text(encoding="utf-8-sig")) for path in files]
    confirmed_indices = [i for i, o in enumerate(outcomes) if o.get("status") == "confirmed"]
    if total_samples is not None:
        needed = total_samples - len(old["sample_id"])
        if needed < 1 or needed > len(confirmed_indices):
            raise ValueError(f"Requested {total_samples} samples, available {len(old['sample_id']) + len(confirmed_indices)}")
        by_publication = sorted(confirmed_indices, key=lambda i: (files[i].stat().st_mtime_ns, files[i].name))
        confirmed_indices = sorted(by_publication[:needed])
    confirmed = [outcomes[i] for i in confirmed_indices]
    print(f"AUDIT: {len(confirmed)} confirmed outcomes; ranking source: {ranking_source}", flush=True)
    if not any(o.get("state_id") == "N0001" for o in confirmed):
        raise ValueError("Original V2 pilot N0001 not present")
    rows, sources, problems = [], [], []
    hashes = set(map(str, old["physical_hash"]))
    for number, outcome in enumerate(confirmed, 1):
        try:
            row, provenance = new_sample(outcome, root, protocol["nominal"],
                                         protocol["observation"], FEATURE_OPTIONS)
            h = str(row["physical_hash"])
            if h in hashes:
                raise ValueError("Duplicate original or new physical state")
            for key in PER_SAMPLE:
                if np.asarray(row[key]).shape != old[key].shape[1:]:
                    raise ValueError("Graph shape mismatch: " + key)
            if str(row["partition"]) != str(outcome["cohort"]):
                raise ValueError("Frozen cohort mismatch")
            hashes.add(h)
            rows.append(row)
            sources.append(provenance)
        except Exception as exc:
            problems.append(dict(state_id=outcome.get("state_id"), error=str(exc)))
        if number % 10 == 0 or number == len(confirmed):
            print(f"AUDIT: {number}/{len(confirmed)} checked; issues={len(problems)}", flush=True)
    if problems:
        write_json(output / "audit.json", dict(status="BLOCKED_SAMPLE_ISSUES",
                                              confirmed_outcomes=len(confirmed), issues=problems))
        raise ValueError("Input audit blocked; inspect audit.json (live campaign unchanged)")
    merged = {key: np.concatenate((old[key], np.asarray([r[key] for r in rows]))) for key in PER_SAMPLE}
    for key in ("Xq", "Xm", "C", "Xq_virtual", "Xm_virtual", "C_virtual",
                "Y_lower", "Y_upper", "Y_midpoint"):
        if not np.isfinite(merged[key]).all():
            raise ValueError("Nonfinite merged array: " + key)
    if len(set(map(str, merged["sample_id"]))) != len(merged["sample_id"]):
        raise ValueError("Duplicate sample IDs")
    if not np.all(merged["label_tier"] == "confirmed"):
        raise ValueError("Weak or excluded labels entered the confirmed snapshot")
    if not np.all((merged["Y_lower"] > 0) & (merged["Y_lower"] <= merged["Y_midpoint"])
                  & (merged["Y_midpoint"] <= merged["Y_upper"])):
        raise ValueError("Y intervals invalid")
    merged.update({key: old[key] for key in old if key not in merged})
    assignment = {str(o["state_id"]): str(o["cohort"]) for o in confirmed}
    if any(str(o["cohort"]) not in {"train", "val", "test"} for o in confirmed):
        raise ValueError("Unexpected frozen cohort")
    # All restoration controls must stay in the base state's assigned cohort.
    from ranking import restored_truth
    truth = restored_truth(confirmed)
    for group in truth:
        if any(assignment[child] != group["cohort"] for child in group["children"].values()
               if child is not None):
            raise ValueError("Restoration family leaks across splits: " + group["base"])
    full_partitions = Counter(map(str, merged["partition"]))
    audited_count = len(merged["sample_id"])
    crossing = None
    if split_policy == "exact811":
        selection, quotas = select_exact_811(merged, confirmed, 24)
        selected_new = {i - 24 for i in selection if i >= 24}
        confirmed = [o for i, o in enumerate(confirmed) if i in selected_new]
        sources = [s for i, s in enumerate(sources) if i in selected_new]
        merged = {key: value[selection] if key in PER_SAMPLE else value
                  for key, value in merged.items()}
        truth = restored_truth(confirmed)
    elif split_policy == "full811":
        merged["partition"], confirmed, quotas, crossing = assign_full_811(merged, confirmed, 24)
        sources = [dict(source, split=row["cohort"]) for source, row in zip(sources, confirmed)]
        truth = restored_truth(confirmed)
    else:
        quotas = None
    partitions = Counter(map(str, merged["partition"]))
    if set(partitions) != {"train", "val", "test"}:
        raise ValueError("One frozen cohort is empty in the current snapshot")
    snapshot_path = output / "snapshot.npz"
    np.savez_compressed(snapshot_path, **merged)
    write_json(output / "confirmed_outcomes.json", confirmed)
    report = dict(status="PASS_ALL_CURRENT_SAMPLES", original_confirmed=24,
                  audited_new_confirmed=len(rows), audited_total=audited_count,
                  selected_new_confirmed=len(confirmed), selected_total=len(merged["sample_id"]),
                  terminal_outcomes=len(outcomes), split_policy=split_policy,
                  requested_ratio=[8, 1, 1], exact_811_quotas=quotas,
                  omitted_after_qualification=audited_count - len(merged["sample_id"]),
                  available_new_confirmed=sum(o.get("status") == "confirmed" for o in outcomes),
                  complete_restoration_groups_crossing_splits=crossing,
                  audited_split=dict(full_partitions), actual_split=dict(partitions),
                  actual_split_fractions={p: partitions[p] / len(merged["sample_id"])
                                          for p in ("train", "val", "test")},
                  confirmed_rank_groups=dict(Counter(g["cohort"] for g in truth
                    if all(child is not None for child in g["children"].values()))),
                  strict_rank_groups=dict(Counter(g["cohort"] for g in truth
                    if g["status"] == "strict_first")),
                  old_graph_sha256=digest(original_file),
                  assembler_sha256=digest(code / "assemble_v2" / "assemble.py"),
                  ranking_sha256=digest(ranking_source), ranking_source=str(ranking_source),
                  feature_extractor_sha256=digest(code / "assemble_v2" / "rlc_features.py"),
                  observation_and_endpoint_provenance=sources,
                  snapshot_sha256=digest(snapshot_path))
    write_json(output / "audit.json", report)
    return report


def rank_groups(outcomes, data):
    from ranking import restored_truth
    indexed = {o["state_id"]: o for o in outcomes}
    groups = []
    for truth in restored_truth(outcomes):
        children = truth["children"]
        if any(c is None for c in children.values()):
            continue
        base = indexed[truth["base"]]
        mask, lower, upper = np.zeros(6), np.zeros(6), np.zeros(6)
        for part, child_id in children.items():
            pos = PARTS.index(part)
            child = indexed[child_id]
            # Improvement = Y_base - Y_restored, since lower Y is healthier.
            lower[pos] = 1 / base["lambda_high"] - 1 / child["lambda_low"]
            upper[pos] = 1 / base["lambda_low"] - 1 / child["lambda_high"]
            mask[pos] = 1
        groups.append(dict(base=base["state_id"], split=truth["cohort"],
                           changed=list(children), best=truth["best"],
                           strict=truth["status"] == "strict_first",
                           mask=mask.tolist(), lower=lower.tolist(), upper=upper.tolist()))
    return groups


def normalize(data, train):
    result, stats = [], {}
    for key in ("Xq", "Xm", "C"):
        x = np.asarray(data[key], dtype=np.float32)
        mean = x[train].mean(axis=0)
        scale = x[train].std(axis=0)
        scale = np.where(scale > 1e-6, scale, 1.)
        result.append((x - mean) / scale)
        stats[key + "_mean"] = mean
        stats[key + "_scale"] = scale
    return result, stats


def interval_metrics(y, lower, upper, pred):
    error = np.abs(pred - y)
    distance = np.maximum(np.maximum(lower - pred, pred - upper), 0)
    return dict(n=int(len(pred)), midpoint_MAE_proxy=float(error.mean()),
                midpoint_RMSE_proxy=float(np.sqrt((error ** 2).mean())),
                interval_MAE=float(distance.mean()),
                inside_interval_fraction=float(np.mean(distance <= 1e-8)))


def train_models(output, args, snapshot_dir=None):
    sys.path.insert(0, str(args.base / "v2" / "code" / "assemble_v2"))
    import torch
    from torch import nn
    from torch.nn import functional as F
    from current_models import Case2Model
    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but torch.cuda.is_available() is false")
    device = torch.device(args.device)
    ablation = snapshot_dir is not None
    source = snapshot_dir if ablation else output
    audit = json.loads((source / "audit.json").read_text(encoding="utf-8"))
    with np.load(source / "snapshot.npz", allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    if ablation and Counter(map(str, data["partition"])) != audit["actual_split"]:
        raise ValueError("Saved partitions differ from the audited split")
    outcome_path = source / "confirmed_outcomes.json"
    outcomes = json.loads(outcome_path.read_text(encoding="utf-8"))
    groups = rank_groups(outcomes, data)
    p = np.asarray(data["partition"]).astype(str)
    train = np.flatnonzero(p == "train")
    val = np.flatnonzero(p == "val")
    test = np.flatnonzero(p == "test")
    if not len(train) or not len(val) or not len(test):
        raise ValueError("All three split partitions must contain audited samples")
    x, stats = normalize(data, train)
    np.savez_compressed(output / "train_only_normalization.npz", **stats)
    xt = [torch.as_tensor(a, dtype=torch.float32, device=device) for a in x]
    variants = [(kind, ALIASES[kind], xt) for kind in MODELS]
    if ablation:
        # Zero standardized Xm in every split, including training. Keep the
        # input width, all C features, mechanism routing and QGNN weights/shape.
        without_rlc = (xt[0], torch.zeros_like(xt[1]), xt[2])
        variants = [("QuantityGNN", "QGNN_Xm_on", xt),
                    ("QuantityGNN", "QGNN_Xm_off", without_rlc)]
    ylo = torch.as_tensor(data["Y_lower"], dtype=torch.float32, device=device)
    yhi = torch.as_tensor(data["Y_upper"], dtype=torch.float32, device=device)
    ym = np.asarray(data["Y_midpoint"], dtype=float)
    index = {}
    # Outcome order follows the snapshot's new sample order; use the saved
    # graph physical hashes instead of assuming that the two orders agree.
    hashes = {str(h): i for i, h in enumerate(data["physical_hash"])}
    from hashlib import sha256
    for outcome in outcomes:
        h = sha256(json.dumps([float(outcome["parameters"][p]) for p in PARTS],
                             separators=(",", ":")).encode()).hexdigest()
        index[outcome["state_id"]] = hashes[h]
    gr_train = [g for g in groups if g["split"] == "train"]
    gr_val = [g for g in groups if g["split"] == "val"]
    gr_test = [g for g in groups if g["split"] == "test"]
    # An incomplete set is not interpreted as negative evidence. Missing
    # entire training/validation groups makes a rank-head comparison invalid.
    rank_available = bool(gr_train and gr_val and gr_test)
    config = dict(snapshot_sha256=digest(source / "snapshot.npz"),
                  model_code_sha256=digest(Path(__file__).with_name("current_models.py")),
                  trainer_code_sha256=digest(Path(__file__)),
                  seeds=args.seeds, epochs=args.epochs, patience=args.patience,
                  batch_size=args.batch_size, rank_weight=args.rank_weight,
                  lr=args.lr, weight_decay=args.weight_decay, device=args.device,
                  torch_version=torch.__version__)
    if ablation:
        if config["torch_version"] != args.original_torch_version:
            raise ValueError("Use the same PyTorch environment as the original comparison")
        config.update(experiment="qgnn_rlc_xm_ablation",
                      confirmed_outcomes_sha256=digest(outcome_path),
                      threads=args.threads)
    config_path = output / "run_config.json"
    if config_path.is_file():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Snapshot, training code, or settings changed; choose a new output directory")
    else:
        write_json(config_path, config)
    results = []
    for kind, variant, inputs in variants:
        for seed in args.seeds:
            target = output / f"{variant}_seed{seed}"
            evaluation = target / "evaluation.json"
            checkpoint = target / "checkpoint.pt"
            if evaluation.is_file():
                old_result = json.loads(evaluation.read_text(encoding="utf-8"))
                if (not checkpoint.is_file() or digest(checkpoint) != old_result.get("checkpoint_sha256")
                        or old_result.get("seed") != seed or old_result.get("architecture") != kind
                        or old_result.get("model") != variant):
                    raise ValueError("Completed model checkpoint or evaluation changed: " + str(target))
                results.append(old_result)
                print(f"REUSED {variant} seed {seed}", flush=True)
                continue
            if ablation:
                print(f"Training {variant} seed {seed}", flush=True)
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = Case2Model(data, kind).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            balanced = False
            probabilities = None
            if kind == "BalancedMechanismGNN" and rank_available:
                tags = [g["best"][0] if g["strict"] else None for g in gr_train]
                counts = Counter(t for t in tags if t)
                if len(counts) > 1:
                    weights = np.array([1 / counts[t] if t in counts else 1 for t in tags], dtype=float)
                    probabilities = weights / weights.sum()
                    balanced = True
            best, best_state, best_epoch, history = float("inf"), None, 0, []
            for epoch in range(1, args.epochs + 1):
                model.train()
                for batch in np.array_split(rng.permutation(train), max(1, int(np.ceil(len(train) / args.batch_size)))):
                    ids = torch.as_tensor(batch, device=device)
                    prediction, _ = model(*(t[ids] for t in inputs))
                    distance = F.relu(ylo[ids] - prediction) + F.relu(prediction - yhi[ids])
                    loss = distance.square().mean()
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.); opt.step()
                if rank_available:
                    order = (rng.choice(len(gr_train), len(gr_train), replace=True, p=probabilities)
                             if balanced else rng.permutation(len(gr_train)))
                    for chunk in np.array_split(order, max(1, int(np.ceil(len(order) / args.batch_size)))):
                        selected = [gr_train[i] for i in chunk]
                        si = torch.as_tensor([index[g["base"]] for g in selected], device=device)
                        mask = torch.as_tensor([g["mask"] for g in selected], device=device, dtype=torch.float32)
                        lo = torch.as_tensor([g["lower"] for g in selected], device=device, dtype=torch.float32)
                        hi = torch.as_tensor([g["upper"] for g in selected], device=device, dtype=torch.float32)
                        _, gain = model(*(t[si] for t in inputs))
                        loss = args.rank_weight * ((F.relu(lo - gain) + F.relu(gain - hi)).square() * mask).sum() / mask.sum()
                        opt.zero_grad(); loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 5.); opt.step()
                model.eval()
                with torch.no_grad():
                    vi = torch.as_tensor(val, device=device)
                    yp, _ = model(*(t[vi] for t in inputs))
                    vp = yp.cpu().numpy()
                    score = interval_metrics(ym[val], data["Y_lower"][val], data["Y_upper"][val], vp)["interval_MAE"]
                    if rank_available:
                        ri = torch.as_tensor([index[g["base"]] for g in gr_val], device=device)
                        _, gp = model(*(t[ri] for t in inputs))
                        gain = gp.cpu().numpy()
                        rank_error = [np.maximum(np.maximum(np.asarray(g["lower"]) - z,
                                                             z - np.asarray(g["upper"])), 0)[np.asarray(g["mask"], bool)].mean()
                                      for g, z in zip(gr_val, gain)]
                        score += args.rank_weight * float(np.mean(rank_error))
                if not np.isfinite(score):
                    raise ValueError("Nonfinite validation loss")
                history.append(dict(epoch=epoch, validation_score=float(score)))
                if score < best:
                    best, best_epoch = score, epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if epoch >= max(10, args.patience) and epoch - best_epoch >= args.patience:
                    break
            model.load_state_dict(best_state); model.eval()
            with torch.no_grad():
                ids = torch.as_tensor(test, device=device)
                yp, _ = model(*(t[ids] for t in inputs))
                predictions = yp.cpu().numpy()
                gain_predictions = {}
                if rank_available:
                    ids = torch.as_tensor([index[g["base"]] for g in gr_test], device=device)
                    _, gp = model(*(t[ids] for t in inputs))
                    gain_predictions = dict(zip((g["base"] for g in gr_test), gp.cpu().numpy()))
            y_rows = [dict(sample_id=str(data["sample_id"][i]),
                           true_Y_interval=[float(data["Y_lower"][i]), float(data["Y_upper"][i])],
                           true_Y_midpoint_proxy=float(ym[i]), predicted_Y=float(value))
                      for i, value in zip(test, predictions)]
            ranking_rows = []
            for g in gr_test:
                if not rank_available:
                    continue
                scores = gain_predictions[g["base"]]
                changed = [PARTS[i] for i, flag in enumerate(g["mask"]) if flag]
                ranked = sorted(changed, key=lambda part: (-float(scores[PARTS.index(part)]), part))
                ranking_rows.append(dict(base=g["base"], changed=changed,
                    predicted_order=ranked, predicted_gain={part: float(scores[PARTS.index(part)]) for part in changed},
                    measured_gain_interval={part: [g["lower"][PARTS.index(part)], g["upper"][PARTS.index(part)]]
                                            for part in changed},
                    strict_first=g["strict"], true_first=g["best"],
                    strict_top1_correct=(ranked[0] == g["best"]) if g["strict"] else None))
            strict = [r["strict_top1_correct"] for r in ranking_rows if r["strict_top1_correct"] is not None]
            result = dict(model=variant, architecture=kind, seed=seed,
                best_epoch=best_epoch, validation_score=best,
                test_Y=interval_metrics(ym[test], data["Y_lower"][test], data["Y_upper"][test], predictions),
                test_ranking=dict(status="EVALUATED" if rank_available else "INSUFFICIENT_GROUPS",
                    complete_test_groups=len(gr_test), strict_test_groups=len(strict),
                    strict_top1_accuracy=float(np.mean(strict)) if strict else None),
                balanced_rank_sampling=balanced, predictions=y_rows, rankings=ranking_rows)
            target.mkdir(exist_ok=True)
            temporary = target / "checkpoint.tmp.pt"
            torch.save(dict(state_dict=best_state, architecture=kind, seed=seed,
                            snapshot_sha256=config["snapshot_sha256"]), temporary)
            temporary.replace(checkpoint)
            result["checkpoint_sha256"] = digest(checkpoint)
            write_json(target / "history.json", history)
            write_json(target / "evaluation.json", result)
            results.append(result)
            print(f"{variant} seed {seed}: interval MAE={result['test_Y']['interval_MAE']:.6f}; "
                  f"strict Top1={result['test_ranking']['strict_top1_accuracy']} "
                  f"(n={len(strict)})", flush=True)
    strict_test_count = sum(g["strict"] for g in gr_test)
    summary = dict(status=("COMPARISON_COMPLETE" if rank_available and strict_test_count
                           else "Y_COMPARISON_ONLY_RANK_EVIDENCE_INSUFFICIENT"),
                   snapshot_sha256=config["snapshot_sha256"],
                   split_policy=audit["split_policy"], actual_split=audit["actual_split"], models={},
                   rank_groups_by_split={name: len(items) for name, items in
                                         (("train", gr_train), ("val", gr_val), ("test", gr_test))},
                   rank_evidence="confirmed single-component restoration controls; only complete two/three-component groups",
                   ranking_input="degraded state's independent observation X; restored-state X excluded")
    for _, variant, _ in variants:
        subset = [r for r in results if r["model"] == variant]
        scores = [r["test_ranking"]["strict_top1_accuracy"] for r in subset]
        scores = [s for s in scores if s is not None]
        summary["models"][variant] = dict(
            Y_interval_MAE_mean=float(np.mean([r["test_Y"]["interval_MAE"] for r in subset])),
            Y_midpoint_MAE_proxy_mean=float(np.mean([r["test_Y"]["midpoint_MAE_proxy"] for r in subset])),
            strict_top1_mean=float(np.mean(scores)) if scores else None,
            strict_rank_groups=subset[0]["test_ranking"]["strict_test_groups"],
            seeds=args.seeds)
    if ablation:
        summary["experiment"] = "qgnn_rlc_xm_ablation"
        summary["feature_change"] = "Xm off: six RLC node feature vectors zeroed after train-only standardization; Xq and C unchanged"
        by_run = {(r["model"], r["seed"]): r for r in results}
        pairs = []
        for seed in args.seeds:
            on, off = (by_run[(variant, seed)] for variant in ("QGNN_Xm_on", "QGNN_Xm_off"))
            on_top1, off_top1 = (r["test_ranking"]["strict_top1_accuracy"] for r in (on, off))
            pairs.append(dict(seed=seed,
                              on_Y_interval_MAE=on["test_Y"]["interval_MAE"],
                              off_Y_interval_MAE=off["test_Y"]["interval_MAE"],
                              Y_interval_MAE_improvement=off["test_Y"]["interval_MAE"] - on["test_Y"]["interval_MAE"],
                              on_strict_top1=on_top1, off_strict_top1=off_top1,
                              strict_top1_improvement=on_top1 - off_top1 if on_top1 is not None and off_top1 is not None else None))
        summary["paired_test_results"] = pairs
    write_json(output / "comparison.json", summary)
    return summary


def verified_snapshot(base, source, ranking_source):
    audit_path, snapshot_path = source / "audit.json", source / "snapshot.npz"
    if not audit_path.is_file() or not snapshot_path.is_file():
        raise ValueError("An existing audited snapshot is required")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("status") != "PASS_ALL_CURRENT_SAMPLES" or digest(snapshot_path) != audit.get("snapshot_sha256"):
        raise ValueError("Frozen snapshot identity changed")
    code = base / "v2" / "code" / "assemble_v2"
    for path, key in ((code / "assemble.py", "assembler_sha256"),
                      (code / "rlc_features.py", "feature_extractor_sha256"),
                      (ranking_source, "ranking_sha256")):
        if digest(path) != audit[key]:
            raise ValueError("Frozen V2 analysis code identity changed: " + path.name)
    return audit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    # Environment defaults let Windows PowerShell launch the audit without
    # forwarding any command-line arguments through its native command parser.
    env = os.environ
    ap.add_argument("--base", type=Path, default=Path(env.get("HWC_BASE", "D:/HWC")))
    ap.add_argument("--output", type=Path,
                    default=Path(env["HWC_COMPARISON_OUTPUT"]) if env.get("HWC_COMPARISON_OUTPUT") else None)
    ap.add_argument("--audit-only", action="store_true", default=env.get("HWC_AUDIT_ONLY") == "1")
    ap.add_argument("--split-policy", choices=("frozen", "exact811", "full811"),
                    default=env.get("HWC_SPLIT_POLICY", "frozen"))
    ap.add_argument("--total-samples", type=int, default=env.get("HWC_TOTAL_SAMPLES"))
    ap.add_argument("--resume", action="store_true", default=env.get("HWC_RESUME") == "1",
                    help="Reuse the already audited frozen snapshot")
    ap.add_argument("--rlc-ablation-from", type=Path, default=env.get("HWC_RLC_ABLATION_FROM"),
                    help="Run the QGNN Xm ablation using an existing completed comparison")
    ap.add_argument("--device", default=env.get("HWC_TRAIN_DEVICE", "cpu"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--rank-weight", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--threads", type=int, default=int(env.get("HWC_TRAIN_THREADS", "4")))
    args = ap.parse_args()
    if args.rlc_ablation_from is None and args.total_samples is not None and (args.split_policy != "full811"
            or args.total_samples < 30 or args.total_samples % 10):
        ap.error("--total-samples requires full811 and a multiple of 10 of at least 30")
    if (min(args.epochs, args.patience, args.batch_size, args.threads) < 1
            or any(seed < 0 for seed in args.seeds) or args.lr <= 0 or args.rank_weight < 0):
        ap.error("Invalid training parameters")
    args.base = args.base.resolve()
    ranking_source = select_ranking_source(args.base, Path(__file__))
    sys.path.insert(0, str(ranking_source.parent))
    sys.path.insert(0, str(args.base / "v2" / "code" / "assemble_v2"))
    if args.rlc_ablation_from is not None:
        source = args.rlc_ablation_from.resolve()
        if source.is_relative_to(args.base / "v2"):
            ap.error("Ablation output must not be inside the live v2 campaign")
        audit = verified_snapshot(args.base, source, ranking_source)
        original = json.loads((source / "run_config.json").read_text(encoding="utf-8"))
        prior_summary = json.loads((source / "comparison.json").read_text(encoding="utf-8"))
        if (original["snapshot_sha256"] != audit["snapshot_sha256"]
                or prior_summary["snapshot_sha256"] != audit["snapshot_sha256"]
                or prior_summary["actual_split"] != audit["actual_split"]
                or "QGNN" not in prior_summary["models"]):
            raise ValueError("Original QGNN comparison does not match the audited snapshot")
        if original["model_code_sha256"] != digest(Path(__file__).with_name("current_models.py")):
            raise ValueError("Use the same current_models.py as the original comparison")
        for key in ("seeds", "epochs", "patience", "batch_size", "rank_weight", "lr", "weight_decay", "device"):
            setattr(args, key, original[key])
        args.original_torch_version = original["torch_version"]
        output = source / "qgnn_rlc_xm_ablation"
        output.mkdir(exist_ok=True)
        print("Using audited snapshot:", source / "snapshot.npz", flush=True)
        print("Ablation output:", output, flush=True)
        print(json.dumps(train_models(output, args, source), ensure_ascii=False), flush=True)
        return
    output = args.output or args.base / "analysis" / ("current_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    output = output.resolve()
    if output == args.base / "v2" or output.is_relative_to(args.base / "v2"):
        ap.error("Output must not be inside the live v2 campaign")
    if args.resume:
        audit = verified_snapshot(args.base, output, ranking_source)
    else:
        output.mkdir(parents=True, exist_ok=False)
        audit = audit_snapshot(args.base, output, args.split_policy, ranking_source, args.total_samples)
    print(json.dumps({k: v for k, v in audit.items()
                      if k != "observation_and_endpoint_provenance"}, ensure_ascii=False), flush=True)
    print("REPORT_DIRECTORY:", output, flush=True)
    if not args.audit_only:
        print(json.dumps(train_models(output, args), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("BLOCKED:", exc, file=sys.stderr)
        raise
