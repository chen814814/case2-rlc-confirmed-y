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


RELEASE = "case2-rlc-confirmed-y-bb68ea90b3a1c76e058d464883ba57128d40608e"
ROLE_PARAMETERS = ("Rs", "Cdc")
SIGNALS = ("Vbus", "Icap")
RAW_SIGNALS = ("Vsrc", "Vbus", "Isrc", "Icpl", "Icap", "Pref", "limit")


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


def audit(base, source, output):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(r"D:\HWC\case1"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    base = args.base.resolve()
    source = (args.source or base / "source_200" / RELEASE / "case1_200").resolve()
    output = (args.output or base / "boundary_followup_v1" / "replay_audit").resolve()
    audit(base, source, output)


if __name__ == "__main__":
    main()
