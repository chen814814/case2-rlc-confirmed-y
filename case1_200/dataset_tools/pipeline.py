"""JSON jobs -> MATLAB raw records -> static graph NPZ + auditable labels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from .labels import loading_boundary
from .case1_virtual import restore_traces

NOMINAL = {
    'case1': dict(Vsrc=100., Rs=.1, Ls=.005, Cdc=.005, P=900., mode=0),
}
SCHEMA = {
    'case1': dict(quantities=['Vsrc', 'Vbus', 'Isrc', 'Icpl', 'Icap', 'Pref'],
                  scales=[100, 100, 10, 10, 10, 1000],
                  mechanisms=['line_transfer', 'capacitance_support', 'constant_power'],
                  links=[[0, 1, 2], [1, 4], [1, 3, 5]]),
}


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def family_split(configurations):
    """Hold out two load families per validation and test set."""
    powers = {}
    for config in configurations:
        family, power = config["family_id"], config["params"]["P"]
        if powers.setdefault(family, power) != power:
            raise ValueError(f"Mixed base powers in {family}")
    families = sorted(powers, key=powers.get)
    if len(families) != 20:
        raise ValueError("Expected the frozen 20 workload families")
    rng = np.random.default_rng(20261207)
    split = {}
    for start in range(0, len(families), 10):
        group = rng.permutation(families[start:start + 10]).tolist()
        split.update(zip(group, ["test", "val", *(["train"] * 8)]))
    return split


def prepare(config_path, output):
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    protocol = cfg["protocol"]
    supply = protocol["supply_test"]
    pulse = supply["observation_pulse"]
    if not (0 < pulse["start"] < pulse["stop"] <= protocol["operation_end"]
            <= protocol["sample_start"] < protocol["sample_end"] < supply["ramp_start"]
            < supply["ramp_end"] < supply["evaluation_start"] < supply["evaluation_end"]
            <= protocol["Tstop"] and 0 < pulse["fraction"] <= .1
            and 0 < supply["min_voltage_fraction"] <= 1
            and 0 < supply["min_power_fraction"] <= 1):
        raise ValueError("Invalid Case 1 schedule or service thresholds")
    if (protocol["Ts"] <= 0 or int(protocol["sample_stride"]) != protocol["sample_stride"]
            or protocol["sample_stride"] < 1):
        raise ValueError("Invalid sample step or stride")
    lambdas = sorted(set(float(value) for value in cfg["lambdas"]) | {1.})
    if len(lambdas) < 2 or lambdas[0] != 1 or not np.isfinite(lambdas).all():
        raise ValueError("Supply tests require baseline 1.0 and at least one higher load")
    configurations = cfg["configurations"]
    if len({c["id"] for c in configurations}) != len(configurations):
        raise ValueError("Duplicate configuration ID")
    splits = family_split(configurations)
    manifest_id = hashlib.sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode()).hexdigest()
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    existing = out / "manifest.json"
    if existing.exists() and json.loads(existing.read_text())["manifest_id"] != manifest_id:
        raise ValueError("Output contains a different manifest; choose a new output directory")
    jobs = []
    for config in configurations:
        if config["case"] != "case1" or not config["params"]["P"] > 0:
            raise ValueError("Expected a Case 1 configuration with positive load")
        family = config["family_id"]
        uid = hashlib.sha256(config["id"].encode()).hexdigest()[:12]
        for index, multiplier in enumerate(lambdas):
            params = dict(config["params"], P=float(config["params"]["P"]) * multiplier)
            jobs.append(dict(id=f"{uid}_l{index:03d}_observation",
                             configuration_id=config["id"], case="case1", family_id=family,
                             split=splits[family], multiplier=multiplier, variant="observation",
                             params=params, injected_mechanisms=config.get("injected_mechanisms"),
                             protocol=protocol))
    manifest = dict(schema_version=1, manifest_id=manifest_id, config=cfg, jobs=jobs,
                    graph_schema=SCHEMA, output_directory=str(out))
    _write_json(existing, manifest)
    return manifest


def aligned_signal(trace, name, target_time):
    if name not in trace:
        raise ValueError(f'Missing required signal {name}')
    t = np.asarray(trace['time'], dtype=float).reshape(-1)
    x = np.asarray(trace[name], dtype=float).reshape(-1)
    q = np.asarray(target_time, dtype=float)
    if (len(t) < 2 or len(x) != len(t) or not np.isfinite(t).all() or not np.isfinite(x).all()
            or np.any(np.diff(t) <= 0) or not np.isfinite(q).all()
            or np.any(q < t[0]) or np.any(q > t[-1])):
        raise ValueError(f'Invalid signal/time coverage: {name}')
    return np.interp(q, t, x)


def _read_record(root, job, manifest_id):
    path = root/'raw'/f"{job['id']}.mat"
    if not path.exists():
        return dict(status='missing')
    r = loadmat(path, simplify_cells=True)['record']
    if r.get('manifest_id') != manifest_id or r.get('job_id') != job['id']:
        raise ValueError(f'Stale or mismatched raw record: {path}')
    if not r.get('execution_fingerprint'):
        raise ValueError(f'Missing model/adapter fingerprint: {path}')
    # scipy reads MATLAB's empty char error field as an empty ndarray.
    # Restore its text meaning before including it in the JSON quality report.
    if isinstance(r.get('error'), np.ndarray) and r['error'].size == 0:
        r['error'] = ''
    return r


def _static_features(obs, job):
    schema = SCHEMA[job['case']]
    t = np.asarray(obs['time'], dtype=float).reshape(-1)
    p = job['protocol']
    indices = np.flatnonzero((t >= p['sample_start']) & (t <= p['sample_end']))[::int(p['sample_stride'])]
    if not len(indices):
        raise ValueError('No static samples in observation interval')
    values = {n: aligned_signal(obs, n, t) for n in schema['quantities']}
    keep = (values["Vbus"][indices] > 20) & (values["Vbus"][indices] < 300)
    keep &= aligned_signal(obs, "limit", t)[indices] < .5
    indices = indices[keep]
    if not len(indices):
        raise ValueError('No operating-range samples before physical termination/limiting')
    xq = np.column_stack([values[n][indices]/s for n, s in zip(schema['quantities'], schema['scales'])])
    nominal = NOMINAL[job['case']]
    xm = np.zeros((len(indices), len(schema['mechanisms']), 3))
    v, i, il, ic, vs, pref = [values[n] for n in ("Vbus", "Isrc", "Icpl", "Icap", "Vsrc", "Pref")]
    di, dv = np.gradient(i, t), np.gradient(v, t)
    xm[:, 0, 0] = ((vs - v - nominal["Rs"] * i - nominal["Ls"] * di) / 100)[indices]
    xm[:, 0, 1] = (nominal["Ls"] * di / 100)[indices]
    xm[:, 1, 0] = ((ic - nominal["Cdc"] * dv) / 10)[indices]
    xm[:, 1, 1] = (ic / 10)[indices]
    xm[:, 2, 0] = ((v * il - pref) / 1000)[indices]
    xm[:, 2, 1] = (pref / np.maximum(v * v, 1) * 10)[indices]
    xm[:, :, 2] = 1
    if not np.isfinite(xq).all() or not np.isfinite(xm).all():
        raise ValueError('Nonfinite static features')
    edges = []
    nq = len(schema['quantities'])
    for k, neighbours in enumerate(schema['links']):
        for q in neighbours:
            edges.extend([(q, nq+k), (nq+k, q)])
    return xq, xm, t[indices], np.asarray(edges, dtype=np.int64).T


def _supply_outcome(obs, job):
    """Check delivered service after the ramp, preserving unknown solver outcomes."""
    status = obs.get('status')
    if status not in ('ok', 'physical_limit'):
        return dict(state='unknown', reason=status)
    p = job['protocol']['supply_test']
    vnom = NOMINAL["case1"]["Vsrc"]
    channels = [("Vbus", "Icpl", "P")]
    t = np.asarray(obs['time']).reshape(-1)
    if not len(t):
        return dict(state='unknown', reason='missing_time')
    if status == 'physical_limit':
        if t[-1] >= p['ramp_start'] and any(
            not .2*vnom <= float(np.asarray(obs[v]).reshape(-1)[-1]) <= 3*vnom
            for v, _, _ in channels
        ):
            return dict(state='fail', reason='post_ramp_voltage_stop')
        return dict(state='unknown', reason='unconfirmed_voltage_stop')
    if t[0] > p['evaluation_start'] or t[-1] < p['evaluation_end']:
        return dict(state='unknown', reason='incomplete_evaluation_window')
    window = t[(t >= p['evaluation_start']) & (t <= p['evaluation_end'])]
    if len(window) < 2:
        return dict(state='unknown', reason='insufficient_evaluation_samples')
    metrics = []
    for voltage, current, demand in channels:
        v = aligned_signal(obs, voltage, window)
        i = aligned_signal(obs, current, window)
        metrics.append(dict(channel=voltage, min_voltage=float(v.min()),
                            mean_power_fraction=float(np.mean(v*i)/job['params'][demand])))
    passed = all(row['min_voltage'] >= vnom*p['min_voltage_fraction']
                 and row['mean_power_fraction'] >= p['min_power_fraction'] for row in metrics)
    return dict(state='pass' if passed else 'fail',
                reason='service_met' if passed else 'service_requirement', metrics=metrics)


def assemble(manifest_path, *, feature_configurations=None):
    path = Path(manifest_path).resolve()
    root = path.parent
    manifest = json.loads(path.read_text(encoding="utf-8"))
    runs, features = [], []
    by_config = {}
    fingerprints = {}
    jobs = manifest["jobs"]
    for done, job in enumerate(jobs, start=1):
        cid = job["configuration_id"]
        raw = _read_record(root, job, manifest["manifest_id"])
        fingerprint = raw.get("execution_fingerprint")
        if fingerprint and fingerprint != fingerprints.setdefault("case1", fingerprint):
            raise ValueError("Mixed Case 1 execution fingerprints; rerun consistently")
        try:
            outcome = _supply_outcome(raw, job)
        except (ValueError, KeyError, IndexError):
            outcome = dict(state="unknown", reason="invalid_supply_trace")
        record = dict(configuration_id=cid, multiplier=job["multiplier"], case="case1",
                      family_id=job["family_id"], split=job["split"], supply_outcome=outcome,
                      observation_status=raw.get("status"), simulation_error=raw.get("error", ""))
        runs.append(record)
        by_config.setdefault(cid, []).append(record)
        if (job["multiplier"] == 1 and outcome["state"] == "pass"
                and (feature_configurations is None or cid in feature_configurations)):
            try:
                base_features = _static_features(raw, job)
                virtual = []
                mask = []
                for candidate in restore_traces(raw, job, NOMINAL["case1"]):
                    try:
                        value = _static_features(candidate, job) if candidate is not None else None
                    except (KeyError, ValueError):
                        value = None
                    virtual.append(tuple(x.mean(axis=0) for x in value[:2]) if value is not None
                                   else tuple(x.mean(axis=0) for x in base_features[:2]))
                    mask.append(value is not None)
                features.append((job, base_features, virtual, mask))
            except (KeyError, ValueError) as exc:
                record["sample_error"] = str(exc)
        if done % 200 == 0 or done == len(jobs):
            print(f"Audit: {done}/{len(jobs)} simulation records checked", flush=True)
    boundaries = {}
    state_map = {"pass": "stable", "fail": "unstable", "unknown": "unknown"}
    for cid, records in by_config.items():
        records.sort(key=lambda record: record["multiplier"])
        boundaries[cid] = loading_boundary([record["multiplier"] for record in records],
                                           [state_map[record["supply_outcome"]["state"]] for record in records])
    analysis_fingerprint = hashlib.sha256(
        b"".join(Path(__file__).with_name(name).read_bytes()
                 for name in ("pipeline.py", "labels.py", "case1_virtual.py"))).hexdigest()
    summary = dict(manifest_id=manifest["manifest_id"], execution_fingerprints=fingerprints,
                   analysis_fingerprint=analysis_fingerprint, runs=runs, boundaries=boundaries, exports={})
    export = root / "case1_static.npz"
    if features:
        schema = SCHEMA["case1"]
        nq, nm = len(schema["quantities"]), len(schema["mechanisms"])
        arrays = {key: [] for key in ("Xq", "Xm", "Y", "Y_mask", "sample_time", "family_id", "split",
                                      "configuration_id", "multiplier", "Y_source")}
        virtual_q, virtual_m, virtual_mask, virtual_ids = [], [], [], []
        for job, (xq, xm, times, edges), virtual, mask in features:
            virtual_q.append([value[0] for value in virtual])
            virtual_m.append([value[1] for value in virtual])
            virtual_mask.append(mask)
            virtual_ids.append(job["configuration_id"])
            y = boundaries[job["configuration_id"]]["inverse_lambda"]
            n = len(times)
            arrays["Xq"].append(xq)
            arrays["Xm"].append(xm)
            arrays["Y"].append(np.full((n, 1), np.nan if y is None else y))
            arrays["Y_mask"].append(np.full((n, 1), y is not None))
            arrays["Y_source"].append(np.full((n, 1), "supply_failure_bracket" if y is not None else "missing"))
            arrays["sample_time"].append(times)
            for key in ("family_id", "split", "configuration_id", "multiplier"):
                arrays[key].append(np.full(n, job[key]))
        combined = {key: np.concatenate(parts, axis=0) for key, parts in arrays.items()}
        combined.update(virtual_configuration_id=np.asarray(virtual_ids),
                        Xq_virtual=np.asarray(virtual_q), Xm_virtual=np.asarray(virtual_m),
                        virtual_mask=np.asarray(virtual_mask), edge_index=edges, quantity_names=np.array(schema["quantities"]),
                        manifest_id=np.array(manifest["manifest_id"]),
                        execution_fingerprint=np.array(fingerprints["case1"]),
                        analysis_fingerprint=np.array(analysis_fingerprint),
                        mechanism_names=np.array(schema["mechanisms"]),
                        node_type=np.array(["quantity"] * nq + ["mechanism"] * nm),
                        Y_names=np.array(["Y"]))
        temporary = root / "case1_static.pending.npz"
        np.savez_compressed(temporary, **combined)
        os.replace(temporary, export)
        summary["exports"]["case1"] = dict(samples=len(combined["Y"]),
            valid_Y_counts=combined["Y_mask"].sum(axis=0).tolist(),
            families=len(set(combined["family_id"])), splits=sorted(set(combined["split"])))
    else:
        export.unlink(missing_ok=True)
        summary["exports"]["case1"] = dict(samples=0)
    _write_json(root / "labels_and_quality.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('prepare'); a.add_argument('--config', required=True); a.add_argument('--output', required=True)
    a = sub.add_parser('assemble'); a.add_argument('--manifest', required=True)
    args = p.parse_args()
    if args.command == 'prepare':
        m = prepare(args.config, args.output)
        print(f"Prepared {len(m['jobs'])} jobs: {Path(args.output).resolve()/'manifest.json'}")
    else:
        r = assemble(args.manifest)
        print(json.dumps(r['exports'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
