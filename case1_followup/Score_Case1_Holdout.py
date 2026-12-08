"""Score the original Case 1 comparison checkpoints on the independent holdout."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np


RELEASE = "case2-rlc-confirmed-y-bb68ea90b3a1c76e058d464883ba57128d40608e"
FEATURE_KEYS = ("Xq", "Xm", "C")
RECOVERY_ROLES = ("restore_line_damping", "restore_bus_capacitance")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_holdout(folder, original, plan, comparison):
    summary = comparison.read(folder / "followup_summary.json")
    require(plan["cohort"] == summary["cohort"] == "holdout7", "Expected the holdout7 campaign")
    require(set(plan["split"].values()) == {"test"}, "Unexpected holdout partition")
    with (folder / "sample_audit.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = {row["configuration_id"]: row for row in rows}
    require(len(rows) == len(labels) == summary["planned_primary"]
            and labels.keys() == plan["primary"].keys(), "Holdout audit does not match its plan")

    with np.load(folder / "confirmed_features.npz", allow_pickle=False) as raw:
        for key in ("edge_index", "Y_names", "quantity_names", "mechanism_names",
                    "execution_fingerprint", "analysis_fingerprint"):
            require(np.array_equal(raw[key], original[key]), f"Training and holdout differ in {key}")
        conf = raw["configuration_id"]
        keep = raw["Y_mask"].reshape(-1).astype(bool) & np.isin(conf, list(labels))
        ids = sorted(set(conf[keep].tolist()))
        require(len(ids) == summary["accepted_y"]
                and set(ids) == {cid for cid, row in labels.items() if row["accepted_y"] == "True"},
                "Holdout audit does not match the confirmed Y archive")
        require(np.all(raw["split"][keep] == "test") and np.allclose(raw["multiplier"][keep], 1),
                "Holdout inputs must be lambda=1 observations")
        virtual_index = {cid: i for i, cid in enumerate(raw["virtual_configuration_id"])}
        positions = [virtual_index[cid] for cid in ids]
        virtual_q = raw["Xq_virtual"][positions, :, :, None]
        virtual_m = raw["Xm_virtual"][positions]
        mask = raw["virtual_mask"][positions].astype(bool)
        q, m, lo, hi, y, kinds, targets = [], [], [], [], [], [], []
        stored_y = raw["Y"].reshape(-1)
        for i, cid in enumerate(ids):
            row = labels[cid]
            matches = keep & (conf == cid)
            state = plan["primary"][cid]
            family = row["family_id"]
            require(row["fault"] == state["fault"] and plan["states"][cid]["family_id"] == family
                    and np.all(raw["family_id"][matches] == family),
                    f"Holdout identity mismatch: {cid}")
            a, b, midpoint = map(float, (row["lambda_lower"], row["lambda_upper"], row["y"]))
            require(1 <= a < b and np.isclose(midpoint, 2 / (a + b))
                    and np.allclose(stored_y[matches], midpoint), f"Invalid confirmed Y: {cid}")
            q.append(raw["Xq"][matches].mean(axis=0)[:, None])
            m.append(raw["Xm"][matches].mean(axis=0))
            lo.append(1 / b)
            hi.append(1 / a)
            y.append(midpoint)
            dual = row["fault"] == "dual"
            kinds.append("double" if dual else "single")
            component = row["strict_preferred_repair"] if dual else row["injected_component"]
            target = comparison.COMPONENT.get(component, -1)
            scorable = bool(mask[i].all() and target >= 0)
            require(scorable == (row["scorable"] == "True"), f"Holdout scoring mask mismatch: {cid}")
            targets.append(target)

    data = dict(Xq=np.array(q), Xm=np.array(m), C=np.empty((len(ids), 0)),
                Xq_virtual=virtual_q, Xm_virtual=virtual_m, C_virtual=np.empty((len(ids), 2, 0)),
                virtual_mask=mask, Y_midpoint=np.array(y), Y_lower=np.array(lo), Y_upper=np.array(hi))
    require(data["Xq"].shape == (len(ids), 6, 1) and data["Xm"].shape == (len(ids), 3, 3)
            and virtual_q.shape == (len(ids), 2, 6, 1) and virtual_m.shape == (len(ids), 2, 3, 3),
            "Unexpected Case 1 feature shapes")
    require(all(np.isfinite(data[key]).all() for key in FEATURE_KEYS)
            and np.isfinite(virtual_q[mask]).all() and np.isfinite(virtual_m[mask]).all(),
            "Nonfinite Case 1 features")
    kinds, targets = np.array(kinds), np.array(targets)
    eligible = mask.all(axis=1) & (targets >= 0)
    require(int((eligible & (kinds == "single")).sum()) == summary["single_scorable"]
            and int((eligible & (kinds == "double")).sum()) == summary["dual_scorable"],
            "Holdout scoreable counts do not match the campaign summary")
    truth = Counter(comparison.REPAIRS[i] for i in targets[eligible & (kinds == "double")])
    labels = dict(ids=ids, categories=kinds, targets=targets)
    return data, labels, dict(accepted_y=len(ids), single=summary["single_scorable"],
                              dual=summary["dual_scorable"], dual_winners=dict(truth))


def assess(model_name, seed, data, labels, base, virtual, comparison):
    require(np.isfinite(base).all() and np.isfinite(virtual[data["virtual_mask"]]).all(),
            f"Nonfinite predictions from {model_name}, seed {seed}")
    virtual[~data["virtual_mask"]] = np.nan
    scored = comparison.score(data, labels, np.arange(len(base)), base, virtual)
    return dict(model=model_name, seed=seed, **scored)


def observed_repairs(folder, plan, data, labels, comparison):
    """Load each planned restoration's own baseline observation and confirmed truth."""
    from dataset_tools.case1_bulk import compare_repairs

    bounds = comparison.read(folder / "boundaries.json")
    indices = np.flatnonzero((labels["categories"] == "double") & (labels["targets"] >= 0)
                             & data["virtual_mask"].all(axis=1))
    require(len(indices) > 0, "No scoreable paired dual-degradation cases")
    inputs, truth, controls = [], [], []
    with np.load(folder / "confirmed_features.npz", allow_pickle=False) as raw:
        ids, y = raw["configuration_id"], raw["Y"].reshape(-1)
        valid = raw["Y_mask"].reshape(-1).astype(bool)
        q, m = raw["Xq"], raw["Xm"]
        for i in indices:
            cid = labels["ids"][i]
            family = plan["states"][cid]["family_id"]
            children = plan["primary"][cid]["repairs"]
            pair = tuple(children[role] for role in RECOVERY_ROLES)
            require(len(set(pair + (cid,))) == 3, f"Invalid restoration IDs: {cid}")
            mapping = {"dual_degraded": bounds[cid],
                       **{role: bounds[child] for role, child in zip(RECOVERY_ROLES, pair)}}
            for boundary in mapping.values():
                require(boundary["status"] == "confirmed" and boundary["lambda_bracket"] is not None,
                        f"Unconfirmed restoration truth: {cid}")
            winner = compare_repairs(mapping, RECOVERY_ROLES)["preferred_repair"]
            require(comparison.COMPONENT.get(winner, -1) == labels["targets"][i],
                    f"Restoration truth differs from the holdout audit: {cid}")
            pair_inputs, pair_y = [], []
            for child in pair:
                matches = (ids == child) & valid
                midpoint = 2 / sum(bounds[child]["lambda_bracket"])
                require(plan["states"][child]["family_id"] == family and matches.any()
                        and np.all(raw["family_id"][matches] == family)
                        and np.all(raw["split"][matches] == "test")
                        and np.allclose(raw["multiplier"][matches], 1)
                        and np.allclose(y[matches], midpoint), f"Missing or inconsistent real observation: {child}")
                pair_inputs.append((q[matches].mean(axis=0)[:, None], m[matches].mean(axis=0)))
                pair_y.append(midpoint)
            inputs.append(pair_inputs)
            truth.append(pair_y)
            controls.append(pair)
    features = dict(Xq=np.asarray([[sample[0] for sample in pair] for pair in inputs]),
                    Xm=np.asarray([[sample[1] for sample in pair] for pair in inputs]),
                    C=np.empty((len(indices), 2, 0)))
    require(all(features[key].shape == data[key + "_virtual"][indices].shape
                and np.isfinite(features[key]).all() for key in FEATURE_KEYS), "Invalid real repair features")
    return dict(indices=indices, features=features, true_y=np.asarray(truth), controls=controls)


def paired_repair_rows(name, seed, data, labels, observed, base_y, virtual_y, observed_y, comparison):
    def pick(values):
        # Use the comparison's sort key, including its component-name tie break.
        return min(range(len(comparison.REPAIRS)), key=lambda j: (values[j], comparison.REPAIRS[j]))

    ix = observed["indices"]
    require(np.isfinite(base_y[ix]).all() and np.isfinite(virtual_y[ix]).all()
            and np.isfinite(observed_y).all(), f"Nonfinite paired predictions: {name}, seed {seed}")
    for position, i in enumerate(ix):
        vr, obs, ref = virtual_y[i], observed_y[position], observed["true_y"][position]
        truth = int(labels["targets"][i])
        virtual_choice, observed_choice = pick(vr), pick(obs)
        row = dict(model=name, seed=seed, configuration=labels["ids"][i],
                   true_best=comparison.REPAIRS[truth],
                   virtual_top1=comparison.REPAIRS[virtual_choice],
                   observed_top1=comparison.REPAIRS[observed_choice],
                   virtual_hit=virtual_choice == truth, observed_hit=observed_choice == truth,
                   true_base_y=float(data["Y_midpoint"][i]), predicted_base_y=float(base_y[i]))
        for j, component in enumerate(comparison.REPAIRS):
            row.update({f"restored_id_{component}": observed["controls"][position][j],
                        f"true_y_{component}": float(ref[j]), f"virtual_y_{component}": float(vr[j]),
                        f"observed_y_{component}": float(obs[j])})
        yield row


def save_paired_diagnostic(output, plan, config, observed, rows, comparison):
    def outcome(group, prefix):
        hits = sum(row[prefix + "_hit"] for row in group)
        by_truth = {}
        for component in comparison.REPAIRS:
            cases = [row for row in group if row["true_best"] == component]
            by_truth[component] = dict(n=len(cases), hits=sum(row[prefix + "_hit"] for row in cases))
        return dict(hits=hits, top1=hits / len(group), by_truth=by_truth,
                    predictions=dict(Counter(row[prefix + "_top1"] for row in group)),
                    mae_by_repair={component: float(np.mean([
                        abs(row[f"{prefix}_y_{component}"] - row[f"true_y_{component}"]) for row in group
                    ])) for component in comparison.REPAIRS})

    models = {}
    for name in comparison.ARMS.values():
        group = [row for row in rows if row["model"] == name]
        models[name] = dict(virtual=outcome(group, "virtual"), observed=outcome(group, "observed"),
                            wrong_to_right=sum(not r["virtual_hit"] and r["observed_hit"] for r in group),
                            right_to_wrong=sum(r["virtual_hit"] and not r["observed_hit"] for r in group),
                            per_seed=[dict(seed=seed, virtual_hits=sum(r["virtual_hit"] for r in group if r["seed"] == seed),
                                           observed_hits=sum(r["observed_hit"] for r in group if r["seed"] == seed))
                                      for seed in config["seeds"]])
    output.mkdir(parents=True, exist_ok=True)
    target = output / "recovery_input_per_case.csv"
    temp = target.with_suffix(".pending")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(target)
    path = output / "recovery_input_diagnostic.json"
    report = dict(status="COMPLETE", cohort="holdout7", families=sorted(plan["split"]),
                  dual_cases_per_seed=len(observed["indices"]), seeds=config["seeds"],
                  training_snapshot_sha256=config["data_sha256"], models=models)
    comparison.save_json(path, report)
    print(json.dumps(dict(dual_cases_per_seed=report["dual_cases_per_seed"], result=str(path)), indent=2), flush=True)


def equilibrium_capacity(source_voltage, base_power, r, l, c, voltage_floor, search_cap):
    """Case 1 ideal-CPL limit under the high-voltage equilibrium and local stability tests."""
    require(np.isfinite([source_voltage, base_power, r, l, c, voltage_floor, search_cap]).all()
            and min(source_voltage, base_power, r, l, c, voltage_floor) > 0 and search_cap >= 1,
            "Invalid input to the Case 1 physical baseline")
    # High branch: P/v**2 = (source_voltage/v - 1)/r, det(J) >= 0.
    # trace(J) <= 0 requires P/v**2 <= r*c/l for an ideal CPL.
    v = max(voltage_floor, source_voltage / 2, source_voltage / (1 + r*r*c/l))
    capacity = (source_voltage - v) * v / (r * base_power)
    return float(np.clip(capacity, .05, search_cap))


def measured_start_inputs(holdout, plan, data, labels, comparison):
    from Audit_Case1_Virtual_Replay import identify_rc, initial_responses
    from dataset_tools.case1_virtual import restore_traces
    from dataset_tools.pipeline import NOMINAL, _read_record, _static_features, aligned_signal

    coarse = holdout / "coarse"
    manifest = comparison.read(coarse / "manifest.json")
    with np.load(holdout / "confirmed_features.npz", allow_pickle=False) as raw:
        require(str(raw["manifest_id"].item()) == manifest["manifest_id"]
                and str(raw["execution_fingerprint"].item()) == plan["model_fingerprint"],
                "Holdout raw manifest differs from the confirmed export")
    jobs = [j for j in manifest["jobs"] if j["multiplier"] == 1]
    baseline = {j["configuration_id"]: j for j in jobs}
    require(len(baseline) == len(jobs), "Duplicate lambda=1 holdout observations")
    expected = data["virtual_mask"]
    measured = dict(data, Xq_virtual=data["Xq_virtual"].copy(), Xm_virtual=data["Xm_virtual"].copy(),
                    virtual_mask=np.zeros_like(expected))
    nominal = NOMINAL["case1"]
    protocol = plan["protocol"]
    voltage_floor = nominal["Vsrc"] * protocol["supply_test"]["min_voltage_fraction"]
    search_cap = max(plan["coarse_grid"])
    physics_y, replay_audit = [], []
    for i, cid in enumerate(labels["ids"]):
        job = baseline[cid]
        require(job["split"] == "test" and job["family_id"] == plan["states"][cid]["family_id"]
                and job["protocol"] == protocol, f"Unexpected baseline protocol or identity: {cid}")
        obs = _read_record(coarse, job, manifest["manifest_id"])
        require(obs["status"] == "ok" and obs.get("execution_fingerprint") == plan["model_fingerprint"],
                f"Missing or unverified holdout baseline: {cid} ({job['id']}.mat)")
        q, m, time, _ = _static_features(obs, job)
        require(np.allclose(q.mean(axis=0)[:, None], data["Xq"][i])
                and np.allclose(m.mean(axis=0), data["Xm"][i]), f"Baseline features differ from archive: {cid}")
        # Both replay and the physical baseline use the degraded observation's R/C estimates.
        est = identify_rc(obs, job, nominal, aligned_signal)
        guarded = {key: float(np.clip(est[key], .1 * nominal[key], 10 * nominal[key])) for key in comparison.REPAIRS}
        source_voltage, base_power = (float(aligned_signal(obs, key, time).mean()) for key in ("Vsrc", "Pref"))
        states = [guarded] + [dict(guarded, **{key: nominal[key]}) for key in comparison.REPAIRS]
        capacities = [equilibrium_capacity(source_voltage, base_power, s["Rs"], nominal["Ls"], s["Cdc"],
                                           voltage_floor, search_cap) for s in states]
        physics_y.append([1 / lam for lam in capacities])
        row = dict(configuration=cid, family=job["family_id"], parent_job_id=job["id"],
                   estimated_Rs=est["Rs"], estimated_Cdc=est["Cdc"], measured_Vsrc=source_voltage,
                   measured_Pref=base_power, physics_base_lambda=capacities[0],
                   physics_Rs_lambda=capacities[1], physics_Cdc_lambda=capacities[2])
        for j, (component, legacy) in enumerate(zip(comparison.REPAIRS, restore_traces(obs, job, nominal))):
            status = "original_unavailable"
            if expected[i, j]:
                require(legacy is not None, f"Cannot reproduce original virtual observation: {cid}/{component}")
                q0, m0, _, _ = _static_features(legacy, job)
                require(np.allclose(q0.mean(axis=0)[:, None], data["Xq_virtual"][i, j])
                        and np.allclose(m0.mean(axis=0), data["Xm_virtual"][i, j]),
                        f"Original virtual features differ from archive: {cid}/{component}")
                # No physical restoration trace is read for the measured-start prediction.
                variants, start = initial_responses(obs, None, legacy, job, nominal, est, component, aligned_signal)
                trace = variants["measured_baseline_start"]
                row.update(start)
                status = "replay_guard_rejected"
                if trace is not None:
                    try:
                        q1, m1, _, _ = _static_features(trace, job)
                    except ValueError as exc:
                        status = f"invalid_corrected_features: {exc}"
                    else:
                        measured["Xq_virtual"][i, j] = q1.mean(axis=0)[:, None]
                        measured["Xm_virtual"][i, j] = m1.mean(axis=0)
                        measured["virtual_mask"][i, j] = True
                        status = "ok"
            row[f"{component}_measured_start_status"] = status
        replay_audit.append(row)
        if (i + 1) % 10 == 0 or i + 1 == len(labels["ids"]):
            print(f"Holdout degraded observations processed: {i + 1}/{len(labels['ids'])}", flush=True)
    return measured, np.asarray(physics_y), replay_audit


def summarize_runs(runs):
    models = {}
    for run in runs:
        models.setdefault(run["model"], []).append(run)
    result = {}
    for name, rows in models.items():
        y = {metric: float(np.mean([r["Y"][metric] for r in rows])) for metric in ("MAE", "interval_MAE", "RMSE")}
        top1 = {}
        for subset in ("single", "multiple", "combined"):
            hits = [row["repair"][subset]["hits"] for row in rows]
            denominator = rows[0]["repair"][subset]["n"]
            category = "double" if subset == "multiple" else subset
            selected = [p for row in rows for p in row["orders"] if p["rank"] == 1 and p["true_best"]
                        and (subset == "combined" or p["kind"] == category)]
            by_truth = {c: dict(n=sum(p["true_best"] == c for p in selected),
                                hits=sum(p["true_best"] == p["component"] == c for p in selected))
                        for c in ("Rs", "Cdc")}
            top1[subset] = dict(n_per_seed=denominator, hits_by_seed=hits, by_truth=by_truth,
                                mean_top1=float(np.mean(hits) / denominator) if denominator else None)
        result[name] = dict(Y_mean=y, repair=top1,
                            per_seed=[dict(seed=r["seed"], Y=r["Y"], repair=r["repair"]) for r in rows])
    return result


def run(base, source, output, compare_recovery_inputs=False, evaluate_measured_start=False):
    sys.path.insert(0, str(source))
    from dataset_tools import case1_compare as comparison
    from dataset_tools.case1_models import Regressor
    import torch

    torch.set_num_threads(1)
    old = base / "bulk200_v1"
    checkpoint_dir = old / "comparison"
    holdout = base / "boundary_followup_v1" / "holdout7"
    config = comparison.read(checkpoint_dir / "training_config.json")
    hashes = dict(data_sha256=old / "case1_static.npz",
                  labels_sha256=old / "case1_recovery_labels.csv", manifest_sha256=old / "manifest.json",
                  model_sha256=source / "dataset_tools" / "case1_models.py",
                  trainer_sha256=source / "dataset_tools" / "case1_compare.py")
    for key, path in hashes.items():
        require(comparison.file_hash(path) == config[key], f"Original training snapshot differs: {path}")
    old_data, old_labels, old_split = comparison.load_data(old)
    plan = comparison.read(holdout / "plan.json")
    require(comparison.read(old / "manifest.json")["manifest_id"] == plan["old_manifest_id"],
            "Holdout was produced from a different Case 1 campaign")
    require(not (set(old_split) & set(plan["split"])), "Holdout overlaps original load families")
    with np.load(old / "case1_static.npz", allow_pickle=False) as original:
        data, labels, coverage = load_holdout(holdout, original, plan, comparison)
    require(not (evaluate_measured_start and compare_recovery_inputs), "Choose one holdout evaluation mode")
    observed = observed_repairs(holdout, plan, data, labels, comparison) if compare_recovery_inputs else None
    measured = physics_y = replay_audit = None
    if evaluate_measured_start:
        measured, physics_y, replay_audit = measured_start_inputs(holdout, plan, data, labels, comparison)
        # Compare all methods on the same accepted recovery pairs.
        data["virtual_mask"] = measured["virtual_mask"]
        paired = data["virtual_mask"].all(axis=1) & (labels["targets"] >= 0)
        coverage["matched_single"] = int((paired & (labels["categories"] == "single")).sum())
        coverage["matched_dual"] = int((paired & (labels["categories"] == "double")).sum())

    train, val = (np.flatnonzero(old_labels["split"] == name) for name in ("train", "val"))
    _, expected = comparison.normalized(old_data, train)
    arrays = {}
    with np.load(checkpoint_dir / "normalization.npz", allow_pickle=False) as saved:
        for key in FEATURE_KEYS:
            mean, scale = saved[key + "_mean"], saved[key + "_scale"]
            require(np.allclose(mean, expected[key + "_mean"])
                    and np.allclose(scale, expected[key + "_scale"]), f"Training scaler mismatch: {key}")
            for suffix in ("", "_virtual"):
                name = key + suffix
                arrays[name] = torch.from_numpy(((data[name] - mean) / scale).astype(np.float32))
            if observed is not None:
                actual = observed["features"][key]
                arrays[key + "_observed"] = torch.from_numpy(((actual - mean) / scale).astype(np.float32))
            if measured is not None:
                x = measured[key + "_virtual"]
                arrays[key + "_measured"] = torch.from_numpy(((x - mean) / scale).astype(np.float32))

    seeds = config["seeds"]
    require(seeds == list(comparison.SEEDS), "Original training comparison seed list is incomplete")
    runs = []
    measured_runs = []
    paired_rows = []
    for seed in seeds:
        for kind, name in comparison.ARMS.items():
            path = checkpoint_dir / f"seed_{seed}" / f"{kind}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            require(checkpoint["architecture"] == kind and checkpoint["seed"] == seed
                    and checkpoint["snapshot_sha256"] == config["data_sha256"],
                    f"Wrong checkpoint: {path}")
            model = Regressor(old_data, kind)
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            with torch.no_grad():
                predicted = model(*(arrays[k] for k in FEATURE_KEYS)).numpy().astype(float)
                restored = model(*(arrays[k + "_virtual"].flatten(0, 1) for k in FEATURE_KEYS))
                restored = restored.reshape(-1, 2).numpy().astype(float)
                if observed is not None:
                    actual = model(*(arrays[k + "_observed"].flatten(0, 1) for k in FEATURE_KEYS))
                    actual = actual.reshape(-1, 2).numpy().astype(float)
                if measured is not None:
                    replay = model(*(arrays[k + "_measured"].flatten(0, 1) for k in FEATURE_KEYS))
                    replay = replay.reshape(-1, 2).numpy().astype(float)
            if observed is not None:
                paired_rows.extend(paired_repair_rows(name, seed, data, labels, observed, predicted,
                                                      restored, actual, comparison))
            else:
                runs.append(assess(name, seed, data, labels, predicted, restored, comparison))
            if measured is not None:
                measured_runs.append(assess(name, seed, measured, labels, predicted, replay, comparison))

    if observed is not None:
        save_paired_diagnostic(output, plan, config, observed, paired_rows, comparison)
        return

    # Reproduce the voltage-drop baseline using the original train and validation indices.
    def voltage_drop(x):
        return x[..., 0, 0] - x[..., 1, 0]

    old_drop, base_drop = voltage_drop(old_data["Xq"]), voltage_drop(data["Xq"])
    variants = [("original", data, runs)]
    if measured is not None:
        variants.append(("measured_start", measured, measured_runs))
    for variant, inputs, scored in variants:
        virtual_drop = voltage_drop(inputs["Xq_virtual"]).reshape(-1)
        pred, ridge = comparison.ridge_predict(
            np.concatenate((old_drop, base_drop, virtual_drop))[:, None], old_data["Y_midpoint"], train, val)
        holdout_pred = pred[len(old_drop):]
        n = len(base_drop)
        scored.append(assess("VoltageDropRidge", None, inputs, labels,
                             holdout_pred[:n], holdout_pred[n:].reshape(-1, 2), comparison))
    if measured is not None:
        measured_runs.append(assess("PhysicalEquilibrium", None, measured, labels,
                                    physics_y[:, 0], physics_y[:, 1:].copy(), comparison))

    orders = [dict(replay=variant, model=r["model"], seed=r["seed"], **row)
              for variant, _, scored in variants for r in scored for row in r["orders"]]
    models = summarize_runs(measured_runs if measured is not None else runs)

    output.mkdir(parents=True, exist_ok=True)
    if orders:
        target = output / "holdout_repair_orders.csv"
        temp = target.with_suffix(".pending")
        with temp.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=orders[0].keys())
            writer.writeheader()
            writer.writerows(orders)
        temp.replace(target)
    if replay_audit:
        from Audit_Case1_Virtual_Replay import write_csv
        write_csv(output / "holdout_measured_start_inputs.csv", replay_audit)
    report = dict(status="COMPLETE", cohort="holdout7", families=sorted(plan["split"]),
                  train_states=len(train), val_states=len(val), seeds=seeds, coverage=coverage,
                  training_snapshot_sha256=config["data_sha256"], voltage_drop_ridge_fit=ridge, models=models)
    if measured is not None:
        report.update(replay="measured_degraded_initial_state",
                      original_replay_matched=summarize_runs(runs),
                      physical_baseline=dict(method="Identified R/C, fixed nominal L, ideal-CPL equilibrium and local stability",
                                             sources="Same degraded lambda=1 observations; no restored traces or injected component values",
                                             constraints="High-voltage branch and the Case 1 service-voltage floor; ideal load delivers the command",
                                             lambda_floor=.05, lambda_cap=max(plan["coarse_grid"]),
                                             repaired_lambda_ties=sum(bool(a == b) for a, b in physics_y[:, 1:])))
    path = output / "holdout_comparison.json"
    comparison.save_json(path, report)
    print(json.dumps(dict(coverage=coverage, result=str(path)), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(r"D:\HWC\case1"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-recovery-inputs", action="store_true",
                      help="Compare virtual and observed restoration inputs for the same strict dual cases.")
    mode.add_argument("--measured-start-physics", action="store_true",
                      help="Score measured-start replay and the Case 1 physical baseline on holdout7.")
    args = parser.parse_args()
    base = args.base.resolve()
    source = (args.source or base / "source_200" / RELEASE / "case1_200").resolve()
    default_output = base / "boundary_followup_v1" / "holdout7" / "evaluation"
    if args.measured_start_physics:
        default_output /= "measured_start_physics"
    output = (args.output or default_output).resolve()
    run(base, source, output, args.compare_recovery_inputs, args.measured_start_physics)


if __name__ == "__main__":
    main()
