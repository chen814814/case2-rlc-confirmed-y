"""Compare the frozen Case 1 replay against saved lambda=1 observations."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import lsim


RELEASE = "case2-rlc-confirmed-y-bb68ea90b3a1c76e058d464883ba57128d40608e"
ROLE_PARAMETERS = ("Rs", "Cdc")
SIGNALS = ("Vbus", "Icap")
RAW_SIGNALS = ("Vsrc", "Vbus", "Isrc", "Icpl", "Icap", "Pref", "limit")
INITIAL_VARIANTS = ("original", "measured_baseline_start", "observed_restored_start_diagnostic")


def identify_rc(record, job, nominal, aligned_signal):
    """Reproduce the coefficients inside case1_virtual.restore_traces."""
    protocol = job["protocol"]
    dt = protocol["Ts"]
    time = np.arange(0, protocol["sample_end"] + dt / 2, dt)
    vs, v, i, ic = (aligned_signal(record, key, time) for key in ("Vsrc", "Vbus", "Isrc", "Icap"))
    # Match the production replay's 1 ms integration intervals.
    nodes = np.arange(0, len(time), max(1, round(.001 / dt)))

    def integral(x):
        return cumulative_trapezoid(x, time, initial=0)[nodes]

    regressors = (np.diff(integral(i)), np.diff(v[nodes]))
    responses = (np.diff(integral(vs - v)) - nominal["Ls"] * np.diff(i[nodes]),
                 np.diff(integral(ic)))
    energy = np.array([np.dot(x, x) for x in regressors])
    if np.any(energy < 1e-12):
        raise ValueError("Insufficient excitation in the original replay estimator")
    estimates = [float(np.dot(x, y) / e) for x, y, e in zip(regressors, responses, energy)]
    if not np.isfinite(estimates).all():
        raise ValueError("Nonfinite R/C estimate")
    return dict(zip(ROLE_PARAMETERS, estimates))


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def waveform_errors(base, virtual, actual, job, aligned_signal, static_features):
    protocol = job["protocol"]
    time = virtual["time"]
    window = time[(time >= protocol["sample_start"]) & (time <= protocol["sample_end"])]
    if len(window) < 2:
        raise ValueError("Missing replay comparison window")
    virtual_q, virtual_m, _, _ = static_features(virtual, job)
    actual_q, actual_m, _, _ = static_features(actual, job)
    result = {}
    for name, unit in (("Vbus", "V"), ("Icap", "A")):
        x_base, x_virtual, x_actual = [aligned_signal(trace, name, window)
                                       for trace in (base, virtual, actual)]
        error = x_virtual - x_actual
        change = rms(x_actual - x_base)
        error_rms = rms(error)
        result.update({
            f"{name}_bias_{unit}": float(error.mean()),
            f"{name}_rmse_{unit}": error_rms,
            f"{name}_max_abs_error_{unit}": float(np.max(np.abs(error))),
            f"{name}_observed_change_rms_{unit}": change,
            f"{name}_virtual_change_rms_{unit}": rms(x_virtual - x_base),
            f"{name}_rmse_over_observed_change": error_rms / change if change > 0 else None,
        })
    # Convert the actual pooled model inputs back to physical units.
    q_delta = virtual_q.mean(axis=0) - actual_q.mean(axis=0)
    m_delta = virtual_m.mean(axis=0) - actual_m.mean(axis=0)
    result.update(pooled_Vbus_bias_V=float(q_delta[1] * 100),
                  pooled_Icap_bias_A=float(q_delta[4] * 10),
                  pooled_cap_residual_bias_A=float(m_delta[1, 0] * 10))
    return result


def compact_stats(values):
    if not values:
        return None
    return dict(median=float(np.median(values)), p90=float(np.percentile(values, 90)),
                maximum=float(np.max(values)))


def write_csv(path, rows):
    temp = path.with_suffix(".pending")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def audit(base, source, output, compare_initial_states=False):
    sys.path.insert(0, str(source))
    from dataset_tools.case1_bulk import REPAIRS, load_manifest, read
    from dataset_tools.case1_virtual import restore_traces
    from dataset_tools.pipeline import NOMINAL, _read_record, _static_features, _supply_outcome, aligned_signal, family_split

    old = base / "bulk200_v1"
    manifest = load_manifest(old)
    quality = read(old / "labels_and_quality.json")
    if quality["manifest_id"] != manifest["manifest_id"]:
        raise ValueError("Original quality report and manifest differ")
    fingerprint = quality["execution_fingerprints"]["case1"]
    nominal = NOMINAL["case1"]
    config = manifest["config"]
    splits = family_split(config["configurations"])
    baseline = [j for j in manifest["jobs"] if j["multiplier"] == 1]
    jobs = {j["configuration_id"]: j for j in baseline}
    if len(jobs) != len(baseline):
        raise ValueError("Duplicate lambda=1 observations in the original manifest")
    cases = [(cid, entry["repairs"]) for cid, entry in config["primary"].items()
             if entry["fault"] == "dual" and splits[jobs[cid]["family_id"]] in ("train", "val")]
    if not cases:
        raise ValueError("No dual-degradation cases in original train/validation families")

    unavailable = {}

    @lru_cache(maxsize=13)
    def observation(cid):
        job = jobs[cid]
        raw_name = job["id"] + ".mat"
        try:
            raw = _read_record(old, job, manifest["manifest_id"])
            if raw["status"] == "missing":
                raise FileNotFoundError(raw_name)
            if raw["execution_fingerprint"] != fingerprint:
                raise ValueError("Model/adapter fingerprint differs")
            result = _supply_outcome(raw, job)
            if result["state"] != "pass":
                raise ValueError(f"Baseline supply audit: {result['state']}, {result['reason']}")
            t = np.asarray(raw["time"], dtype=float).reshape(-1)
            stop = job["protocol"]["sample_end"] + job["protocol"]["Ts"]
            last = min(len(t), np.searchsorted(t, stop, side="right") + 1)
            return {k: np.array(raw[k], dtype=float).reshape(-1)[:last].copy()
                    for k in ("time", *RAW_SIGNALS)}
        except (KeyError, ValueError, OSError, TypeError) as exc:
            unavailable[cid] = dict(configuration_id=cid, job_id=job["id"], raw_file=raw_name,
                                    status="missing" if isinstance(exc, FileNotFoundError) else "unusable",
                                    detail=str(exc))
            return None

    if compare_initial_states:
        audit_initial_states(old, source, output, cases, jobs, observation, unavailable, manifest, nominal)
        return

    identification, waveforms = [], []
    for i, (cid, repairs) in enumerate(cases, 1):
        job = jobs[cid]
        family = job["family_id"]
        partition = splits[family]
        base_trace = observation(cid)
        row = dict(configuration_id=cid, family_id=family, split=partition, raw_file=job["id"] + ".mat")
        for key in ROLE_PARAMETERS:
            row[f"set_{key}"] = job["params"][key]
        estimates = {}
        virtual = (None, None)
        if base_trace is None:
            row.update(status="base_unavailable", detail=unavailable[cid]["detail"])
        else:
            try:
                estimates = identify_rc(base_trace, job, nominal, aligned_signal)
                for key, value in estimates.items():
                    row[f"estimated_{key}"] = value
                    row[f"{key}_relative_error_pct"] = 100 * (value / row[f"set_{key}"] - 1)
                row.update(status="ok", detail="")
            except (KeyError, ValueError, FloatingPointError) as exc:
                row.update(status="identification_failed", detail=str(exc))
            if estimates:
                try:
                    virtual = restore_traces(base_trace, job, nominal)
                except (KeyError, ValueError, FloatingPointError) as exc:
                    row["detail"] = f"Replay error: {exc}"
        identification.append(row)
        for role, component, predicted in zip(REPAIRS, ROLE_PARAMETERS, virtual):
            child = repairs[role]
            control = jobs[child]
            expected = dict(job["params"], **{component: nominal[component]})
            if control["family_id"] != family or control["params"] != expected:
                raise ValueError(f"Unexpected physical restoration mapping: {cid} / {child}")
            pair = dict(configuration_id=cid, family_id=family, split=partition, repair=component,
                        base_raw_file=job["id"] + ".mat", restored_configuration_id=child,
                        restored_raw_file=control["id"] + ".mat")
            actual = observation(child)
            if base_trace is None:
                pair.update(status="base_unavailable", detail=unavailable[cid]["detail"])
            elif actual is None:
                pair.update(status="control_unavailable", detail=unavailable[child]["detail"])
            elif predicted is None:
                pair.update(status="replay_unavailable", detail=row["detail"] or "Current replay validity checks rejected this trace")
            else:
                try:
                    pair.update(waveform_errors(base_trace, predicted, actual, control, aligned_signal, _static_features))
                    pair.update(status="ok", detail="")
                except (KeyError, ValueError, FloatingPointError) as exc:
                    pair.update(status="waveform_comparison_failed", detail=str(exc))
            waveforms.append(pair)
        if i == len(cases) or i % 10 == 0:
            print(f"Audited {i}/{len(cases)} dual-degradation states", flush=True)

    partitions = {}
    for partition in ("train", "val"):
        id_rows = [row for row in identification if row["split"] == partition]
        wave_rows = [row for row in waveforms if row["split"] == partition]
        repairs = {}
        for component in ROLE_PARAMETERS:
            selected = [r for r in wave_rows if r["repair"] == component]
            good = [r for r in selected if r["status"] == "ok"]
            metrics = ("Vbus_bias_V", "Vbus_rmse_V", "Vbus_rmse_over_observed_change",
                       "Icap_bias_A", "Icap_rmse_A", "Icap_rmse_over_observed_change",
                       "pooled_Vbus_bias_V", "pooled_Icap_bias_A", "pooled_cap_residual_bias_A")
            repairs[component] = dict(compared=len(good), status=dict(Counter(r["status"] for r in selected)),
                                      metrics={key: compact_stats([r[key] for r in good if r[key] is not None])
                                               for key in metrics})
        errors = {key: [r[f"{key}_relative_error_pct"] for r in id_rows if r["status"] == "ok"]
                  for key in ROLE_PARAMETERS}
        partitions[partition] = dict(dual_cases=len(id_rows), families=sorted({r["family_id"] for r in id_rows}),
                                     identification_status=dict(Counter(r["status"] for r in id_rows)),
                                     identification_errors_pct={key: dict(signed=compact_stats(values),
                                                                          absolute=compact_stats([abs(v) for v in values]))
                                                                for key, values in errors.items()},
                                     repairs=repairs)

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "rc_identification.csv", identification)
    write_csv(output / "replay_waveform_audit.csv", waveforms)
    n = sum(r["status"] == "ok" for r in waveforms)
    protocol = config["protocol"]
    report = dict(status="COMPLETE" if n == len(waveforms) else "PARTIAL" if n else "NO_COMPARISONS",
                  planned_dual_cases=len(cases), planned_repair_pairs=len(waveforms), compared_repair_pairs=n,
                  identification_cases=sum(r["status"] == "ok" for r in identification),
                  sample_window_s=[protocol["sample_start"], protocol["sample_end"]],
                  manifest_id=manifest["manifest_id"], model_fingerprint=fingerprint,
                  partitions=partitions, unavailable_observations=list(unavailable.values()))
    path = output / "virtual_replay_audit.json"
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)
    print(json.dumps(dict(status=report["status"], compared_repair_pairs=n,
                          planned_repair_pairs=len(waveforms), result=str(path)), indent=2), flush=True)


def initial_responses(base, control, original, job, nominal, est, component, aligned_signal):
    """Add the homogeneous response to an otherwise unchanged legacy replay."""
    time = original["time"]
    pulse = job["protocol"]["supply_test"]["observation_pulse"]
    pre = (time >= pulse["start"] / 2) & (time < pulse["start"])
    if not pre.any():
        raise ValueError("No samples for the original replay reference state")
    names = ("Isrc", "Vbus")
    reference = np.array([aligned_signal(base, k, time[pre]).mean() for k in names])
    parent_start = np.array([aligned_signal(base, k, [time[0]])[0] for k in names])
    states = [(INITIAL_VARIANTS[1], parent_start)]
    starts = dict(base_start_Isrc_A=float(parent_start[0]), base_start_Vbus_V=float(parent_start[1]),
                  reference_Isrc_A=float(reference[0]), reference_Vbus_V=float(reference[1]))
    if control is not None:
        restored_start = np.array([aligned_signal(control, k, [time[0]])[0] for k in names])
        states.append((INITIAL_VARIANTS[2], restored_start))
        starts.update(recorded_restored_start_Isrc_A=float(restored_start[0]),
                      recorded_restored_start_Vbus_V=float(restored_start[1]))
    p0 = aligned_signal(base, "Pref", time[pre]).mean()
    inductance = nominal["Ls"]

    def free_response(params, initial):
        r, c = params["Rs"], params["Cdc"]
        a = np.array([[-r / inductance, -1 / inductance],
                      [1 / c, p0 / (c * reference[1] ** 2)]])
        return lsim((a, np.zeros((2, 1)), np.eye(2), np.zeros((2, 1))),
                    U=None, T=time, X0=initial - reference)[1]

    base_response = free_response(est, parent_start)
    repair = dict(est, **{component: nominal[component]})
    p, base_v, base_i, load, cap = (aligned_signal(base, k, time)
                                    for k in ("Pref", "Vbus", "Isrc", "Icpl", "Icap"))
    result = {"original": original}
    for variant, state in states:
        di, dv = (free_response(repair, state) - base_response).T
        v, i = original["Vbus"] + dv, original["Isrc"] + di
        if (not np.isfinite([v, i]).all() or np.max(np.abs(v - base_v)) > .25 * nominal["Vsrc"]
                or np.min(v) < .2 * nominal["Vsrc"]):
            result[variant] = None
            continue
        load_delta = p / v - p / base_v
        result[variant] = dict(original, Vbus=v, Isrc=i, Icpl=load + load_delta,
                               Icap=cap + (i - base_i) - load_delta)
    return result, starts


def frozen_rank_scores(old, source, cases):
    import torch
    from dataset_tools import case1_compare as cc
    from dataset_tools.case1_models import Regressor

    checkpoint_dir = old / "comparison"
    config = cc.read(checkpoint_dir / "training_config.json")
    for key, path in dict(data_sha256=old / "case1_static.npz", labels_sha256=old / "case1_recovery_labels.csv",
                          manifest_sha256=old / "manifest.json", model_sha256=source / "dataset_tools" / "case1_models.py",
                          trainer_sha256=source / "dataset_tools" / "case1_compare.py").items():
        if cc.file_hash(path) != config[key]:
            raise ValueError(f"Original training snapshot differs: {path}")
    if config["seeds"] != list(cc.SEEDS):
        raise ValueError("Unexpected original training seeds")
    if not cases:
        return [], {}
    torch.set_num_threads(1)
    original_data, labels, _ = cc.load_data(old)
    train = np.flatnonzero(labels["split"] == "train")
    _, expected = cc.normalized(original_data, train)
    keys = ("Xq", "Xm", "C")
    shape = (len(INITIAL_VARIANTS), len(cases), len(ROLE_PARAMETERS))
    features = {
        "Xq": np.array([[case["features"][m][0] for case in cases] for m in INITIAL_VARIANTS]),
        "Xm": np.array([[case["features"][m][1] for case in cases] for m in INITIAL_VARIANTS]),
        "C": np.empty((*shape, 0)),
    }
    tensors = []
    with np.load(checkpoint_dir / "normalization.npz", allow_pickle=False) as saved:
        for key in keys:
            mean, scale = saved[key + "_mean"], saved[key + "_scale"]
            if (not np.allclose(mean, expected[key + "_mean"]) or not np.allclose(scale, expected[key + "_scale"])):
                raise ValueError(f"Training scaler mismatch: {key}")
            x = ((features[key] - mean) / scale).astype(np.float32)
            tensors.append(torch.from_numpy(x).flatten(0, 2))
    rows, summary = [], {}
    for seed in config["seeds"]:
        for kind, name in cc.ARMS.items():
            path = checkpoint_dir / f"seed_{seed}" / f"{kind}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if (checkpoint["architecture"] != kind or checkpoint["seed"] != seed
                    or checkpoint["snapshot_sha256"] != config["data_sha256"]):
                raise ValueError(f"Wrong checkpoint: {path}")
            model = Regressor(original_data, kind)
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            with torch.no_grad():
                pred = model(*tensors).numpy().reshape(shape)
            if not np.isfinite(pred).all():
                raise ValueError(f"Nonfinite replay scores: {name}, seed {seed}")
            for variant, per_case in zip(INITIAL_VARIANTS, pred):
                for case, values in zip(cases, per_case):
                    a, b = map(float, values)
                    best = "Rs" if a < b else "Cdc"  # Original alphabetical tie break.
                    rows.append(dict(model=name, seed=seed, variant=variant, split=case["split"],
                                     configuration_id=case["configuration_id"], true_best=case["true_best"],
                                     predicted_best=best, hit=int(best == case["true_best"]),
                                     predicted_Y_Rs=a, predicted_Y_Cdc=b))
    for partition in ("train", "val"):
        summary[partition] = {}
        for name in cc.ARMS.values():
            model_rows = [row for row in rows if row["split"] == partition and row["model"] == name]
            by_variant = {}
            for variant in INITIAL_VARIANTS:
                group = [row for row in model_rows if row["variant"] == variant]
                per_seed = [{"seed": seed, "hits": sum(r["hit"] for r in group if r["seed"] == seed),
                             "n": sum(r["seed"] == seed for r in group)} for seed in config["seeds"]]
                hits = sum(r["hit"] for r in group)
                by_truth = {c: dict(hits=sum(r["hit"] for r in group if r["true_best"] == c),
                                    n=sum(r["true_best"] == c for r in group)) for c in ROLE_PARAMETERS}
                by_variant[variant] = dict(top1=hits / len(group) if group else None,
                                           per_seed=per_seed, by_truth=by_truth)
            summary[partition][name] = by_variant
    return rows, summary


def audit_initial_states(old, source, output, cases, jobs, observation, unavailable, manifest, nominal):
    from dataset_tools.case1_bulk import REPAIRS
    from dataset_tools.case1_virtual import restore_traces
    from dataset_tools.pipeline import _static_features, aligned_signal, family_split

    with (old / "case1_recovery_labels.csv").open(encoding="utf-8-sig", newline="") as stream:
        truth = {r["configuration_id"]: r for r in csv.DictReader(stream)}
    splits = family_split(manifest["config"]["configurations"])
    waveform_rows, ranking_cases = [], []
    for j, (cid, repairs) in enumerate(cases, 1):
        job = jobs[cid]
        family, split = job["family_id"], splits[job["family_id"]]
        base_trace = observation(cid)
        legacy = (None, None) if base_trace is None else restore_traces(base_trace, job, nominal)
        est = identify_rc(base_trace, job, nominal, aligned_signal) if any(x is not None for x in legacy) else None
        features = {variant: [] for variant in INITIAL_VARIANTS}
        for role, component, original in zip(REPAIRS, ROLE_PARAMETERS, legacy):
            child = repairs[role]
            control = jobs[child]
            if control["family_id"] != family or control["params"] != dict(job["params"], **{component: nominal[component]}):
                raise ValueError(f"Unexpected physical restoration mapping: {cid} / {child}")
            real = observation(child)
            traces, starts = {}, {}
            detail = "Original virtual replay unavailable" if original is None else "Restored observation unavailable"
            if original is not None and real is not None:
                traces, starts = initial_responses(base_trace, real, original, job, nominal, est, component, aligned_signal)
                detail = "Replay voltage guard rejected the corrected trace"
            for variant in INITIAL_VARIANTS:
                row = dict(configuration_id=cid, family_id=family, split=split, repair=component,
                           restored_configuration_id=child, variant=variant, **starts)
                trace = traces.get(variant)
                if trace is None:
                    row.update(status="unavailable", detail=detail)
                else:
                    try:
                        row.update(waveform_errors(base_trace, trace, real, control, aligned_signal, _static_features))
                        q, m, _, _ = _static_features(trace, job)
                        features[variant].append((q.mean(axis=0)[:, None], m.mean(axis=0)))
                        row.update(status="ok", detail="")
                    except (KeyError, ValueError, FloatingPointError) as exc:
                        row.update(status="unavailable", detail=str(exc))
                waveform_rows.append(row)
        label = truth[cid]
        if (label["training_ready"] == "True" and label["recovery_reason"] == "unique_positive_repair"
                and all(len(pair) == 2 for pair in features.values())):
            winner = dict(zip(REPAIRS, ROLE_PARAMETERS))[label["strict_preferred_repair"]]
            ranking_cases.append(dict(configuration_id=cid, split=split, true_best=winner,
                                      features={key: tuple(np.stack(x) for x in zip(*pair))
                                                for key, pair in features.items()}))
        if j % 10 == 0 or j == len(cases):
            print(f"Compared initial states on {j}/{len(cases)} dual-degradation states", flush=True)

    metrics = ("Vbus_rmse_V", "Icap_rmse_A", "Vbus_rmse_over_observed_change", "Icap_rmse_over_observed_change",
               "pooled_Vbus_bias_V", "pooled_Icap_bias_A", "pooled_cap_residual_bias_A")
    summaries = {}
    for partition in ("train", "val"):
        summaries[partition] = {}
        for component in ROLE_PARAMETERS:
            group = [r for r in waveform_rows if r["split"] == partition and r["repair"] == component]
            good = {variant: {r["configuration_id"]: r for r in group if r["variant"] == variant and r["status"] == "ok"}
                    for variant in INITIAL_VARIANTS}
            matched = sorted(set.intersection(*(set(rows) for rows in good.values())))
            summaries[partition][component] = dict(
                matched_pairs=len(matched), valid_pairs={key: len(rows) for key, rows in good.items()},
                metrics={key: {metric: compact_stats([rows[cid][metric] for cid in matched if rows[cid][metric] is not None])
                               for metric in metrics} for key, rows in good.items()},
                paired_rmse_reduced={key: {metric: sum(rows[cid][metric] < good["original"][cid][metric] for cid in matched)
                                           for metric in metrics[:2]} for key, rows in good.items() if key != "original"})
    ranking_rows, ranks = frozen_rank_scores(old, source, ranking_cases)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "replay_initial_state_waveforms.csv", waveform_rows)
    if ranking_rows:
        write_csv(output / "replay_initial_state_rankings.csv", ranking_rows)
    report = dict(manifest_id=manifest["manifest_id"], planned_repair_pairs=2 * len(cases),
                  matched_waveform_pairs=sum(item["matched_pairs"] for split in summaries.values() for item in split.values()),
                  variants=dict(original="Original zero-deviation starts",
                                measured_baseline_start="Measured degraded start for base and both replacements",
                                observed_restored_start_diagnostic="Recorded physical-restoration starts; diagnostic only"),
                  partitions=summaries, strict_cases={s: sum(c["split"] == s for c in ranking_cases) for s in ("train", "val")},
                  frozen_rankings=ranks, unavailable_observations=list(unavailable.values()))
    path = output / "replay_initial_state_audit.json"
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)
    print(json.dumps(dict(matched_waveform_pairs=report["matched_waveform_pairs"],
                          strict_cases=report["strict_cases"], result=str(path)), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(r"D:\HWC\case1"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-initial-states", action="store_true",
                        help="Compare replay initial states on original train/validation families.")
    args = parser.parse_args()
    base = args.base.resolve()
    source = (args.source or base / "source_200" / RELEASE / "case1_200").resolve()
    folder = "replay_initial_state_audit" if args.compare_initial_states else "replay_audit"
    output = (args.output or base / "boundary_followup_v1" / folder).resolve()
    audit(base, source, output, args.compare_initial_states)


if __name__ == "__main__":
    main()
