"""Generate and audit the 200-configuration single-bus CPL experiment."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .labels import loading_boundary
from .case1_virtual import restore_traces
from .pipeline import NOMINAL, _read_record, _static_features, _supply_outcome, _write_json, assemble, prepare


ROOT = Path(__file__).resolve().parents[1]
CASE = "case1"
DESIGN = "case1_bulk_200_v1"
GRID = (1, 1.25, 1.4, 1.55, 1.7, 1.85, 2, 2.2, 2.45, 2.75, 3.1, 3.5, 4)
REPAIRS = ("restore_line_damping", "restore_bus_capacitance")
STATES = ("pass", "fail", "unknown")
SMOKE_FAMILY = "case1_p450"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def study_config():
    template = read(ROOT / "development/dataset/configs/supply_margin_pilot.json")
    protocol = template["protocol"]
    protocol["supply_test"]["observation_pulse"] = dict(start=0.02, stop=0.07, fraction=0.02)
    rng = np.random.default_rng(42)
    configs = []
    primary = {}
    for power in range(450, 335, -6):
        family = f"case1_p{power}"
        resistances = np.array([0.072, 0.083, 0.090])
        capacitances = np.array([0.00350, 0.00390, 0.00425])
        if family != SMOKE_FAMILY:
            resistances += rng.uniform(-0.002, 0.002, size=3)
            capacitances += rng.uniform(-0.00015, 0.00015, size=3)
        nominal = {**NOMINAL[CASE], "P": power}
        resistances = [nominal["Rs"], *resistances.round(6).tolist()]
        capacitances = [nominal["Cdc"], *capacitances.round(8).tolist()]

        def config_id(r, c):
            return f"{family}_r{r}_c{c}"

        def add(r, c):
            identifier = config_id(r, c)
            configs.append(dict(id=identifier, family_id=family, case=CASE,
                                params={**nominal, "Rs": resistances[r], "Cdc": capacitances[c]}))
            return identifier

        add(0, 0)
        for level in (1, 2, 3):
            line = add(level, 0)
            capacitor = add(0, level)
            if level in (1, 3):
                primary[line] = dict(fault="line_only", injected="Rs")
                primary[capacitor] = dict(fault="capacitance_only", injected="Cdc")
        for r, c in ((1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2)):
            cid = add(r, c)
            primary[cid] = dict(fault="dual", repairs=dict(zip(REPAIRS, (config_id(0, c),
                                                                       config_id(r, 0)))))
    return dict(schema_version=1, seed=42, protocol=protocol, lambdas=list(GRID),
                configurations=configs, bulk_design=DESIGN, primary=primary)


def load_manifest(output):
    manifest = read(output / "manifest.json")
    if manifest["config"].get("bulk_design") != DESIGN:
        raise ValueError(f"Expected a {DESIGN} manifest in {output}.")
    return manifest


def prepare_output(output):
    path = output / "manifest.json"
    if path.exists():
        manifest = load_manifest(output)
        if manifest["config"] != study_config():
            raise ValueError("This directory contains a different campaign configuration.")
    else:
        output.mkdir(parents=True, exist_ok=True)
        # Stage beside the output, then publish the ordered manifest atomically.
        with TemporaryDirectory(dir=output) as temporary:
            stage = Path(temporary)
            _write_json(stage / "config.json", study_config())
            manifest = prepare(stage / "config.json", stage / "prepared")
            manifest["jobs"].sort(key=lambda job: (job["multiplier"], job["family_id"] != SMOKE_FAMILY,
                                                  job["family_id"], job["configuration_id"]))
            manifest["output_directory"] = str(output)
            staged = stage / "manifest.json"
            _write_json(staged, manifest)
            staged.replace(path)
    print(f"{len(manifest['config']['primary'])} primary configurations, "
          f"{len(manifest['config']['configurations'])} physical configurations, "
          f"{len(manifest['jobs'])} simulations.")
    return manifest


def smoke(output):
    manifest = load_manifest(output)
    retryable = False
    rejected = []
    for job in manifest["jobs"]:
        if job["multiplier"] != 1 or job["family_id"] != SMOKE_FAMILY:
            continue
        raw = _read_record(output, job, manifest["manifest_id"])
        state = _supply_outcome(raw, job)
        print(f"{job['configuration_id']}: {state['state']} ({state['reason']})")
        retryable |= raw["status"] not in ("ok", "physical_limit")
        if state["state"] != "pass":
            rejected.append(job["configuration_id"])
    if retryable:
        return 2
    return int(bool(rejected))


def pilot(output):
    """Confirm that the first workload family is usable before dispatching the full grid."""
    manifest = load_manifest(output)
    jobs = [j for j in manifest["jobs"] if j["family_id"] == SMOKE_FAMILY]
    if len(jobs) != 13 * len(GRID):
        raise ValueError("Unexpected pilot family size.")
    curves = {}
    identities = set()
    paired = set()
    for job in jobs:
        raw = _read_record(output, job, manifest["manifest_id"])
        if raw.get("execution_fingerprint"):
            identities.add(raw["execution_fingerprint"])
        assessment = _supply_outcome(raw, job)
        state = assessment["state"]
        if job["multiplier"] == 1 and state == "pass":
            try:
                _static_features(raw, job)
                repairs = restore_traces(raw, job, NOMINAL[CASE])
                if all(repair is not None for repair in repairs):
                    for repair in repairs:
                        _static_features(repair, job)
                    paired.add(job["configuration_id"])
            except (KeyError, ValueError):
                state = "unknown"
        curves.setdefault(job["configuration_id"], []).append((job["multiplier"], state))
    if len(identities) != 1:
        raise ValueError("Pilot did not produce a single verified execution identity.")
    state_map = {"pass": "stable", "fail": "unstable", "unknown": "unknown"}
    boundaries = {}
    for key, points in curves.items():
        points.sort()
        boundaries[key] = loading_boundary([x for x, _ in points], [state_map[s] for _, s in points])
    reference_ids = [f"{SMOKE_FAMILY}_r{r}_c{c}" for r, c in ((0, 0), (1, 3), (0, 3), (1, 0))]
    primary = manifest["config"]["primary"]
    ranked = {}
    for cid, info in primary.items():
        if cid in boundaries and info["fault"] == "dual":
            row = {"dual_degraded": boundaries[cid]}
            row.update({role: boundaries[child] for role, child in info["repairs"].items()})
            winner = compare_repairs(row, REPAIRS)["preferred_repair"]
            if winner is not None:
                ranked[cid] = winner
    dual_replay = sorted(key for key in paired if primary.get(key, {}).get("fault") == "dual"
                         and boundaries[key]["valid"])
    passed = all(boundaries[key]["valid"] for key in reference_ids) and bool(dual_replay)
    result = dict(status="PILOT_OK" if passed else "PILOT_BLOCKED",
                  manifest_id=manifest["manifest_id"], execution_fingerprint=next(iter(identities)),
                  physical_configurations=len(curves), simulations=len(jobs),
                  bracketed=sum(row["valid"] for row in boundaries.values()),
                  references={key: boundaries[key] for key in reference_ids},
                  strict_dual_winners=ranked,
                  dual_states_with_two_valid_virtual_repairs=dual_replay)
    _write_json(output / "case1_pilot_summary.json", result)
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


def compare_repairs(boundaries, roles):
    dual = boundaries["dual_degraded"]["lambda_bracket"]
    repairs = {}
    for role in roles:
        restored = boundaries[role]["lambda_bracket"]
        if dual is None or restored is None:
            repairs[role] = dict(delta_M=None, delta_M_interval=None)
        else:
            repairs[role] = dict(delta_M=(sum(restored) - sum(dual)) / 2,
                                 delta_M_interval=[restored[0] - dual[1], restored[1] - dual[0]])
    a, b = (boundaries[role]["lambda_bracket"] for role in roles)
    preferred = None
    if a is not None and b is not None and dual is not None:
        for role, better, other in ((roles[0], a, b), (roles[1], b, a)):
            if better[0] > max(other[1], dual[1]):
                preferred = role
    return dict(repairs=repairs, preferred_repair=preferred)



def bracket_values(boundary):
    return boundary["lambda_bracket"] or (None, None)


def report(output):
    manifest_path = output / "manifest.json"
    manifest = load_manifest(output)
    config = manifest["config"]
    primary = config["primary"]
    summary = assemble(manifest_path)
    export_path = output / "case1_static.npz"
    exported = set()
    if export_path.exists():
        with np.load(export_path, allow_pickle=False) as data:
            exported = set(data["configuration_id"][data["Y_mask"].reshape(-1)].tolist())
    boundaries = summary["boundaries"]
    baseline_jobs = {job["configuration_id"]: job["id"] for job in manifest["jobs"]
                     if job["multiplier"] == 1}
    counts = {fault: Counter() for fault in ("line_only", "capacitance_only", "dual")}
    rows = []
    for state in config["configurations"]:
        cid = state["id"]
        if cid not in primary:
            continue
        design = primary[cid]
        boundary = boundaries[cid]
        lo, hi = bracket_values(boundary)
        count = counts[design["fault"]]
        count["planned"] += 1
        count["bracketed"] += int(boundary["valid"])
        count["training_ready"] += int(cid in exported)
        row = dict(configuration_id=cid, family_id=state["family_id"], fault=design["fault"],
                   baseline_job_id=baseline_jobs[cid], resistance_ohm=state["params"]["Rs"],
                   capacitance_f=state["params"]["Cdc"], baseline_power_w=state["params"]["P"],
                   lambda_lower=lo, lambda_upper=hi, y=boundary["inverse_lambda"],
                   boundary_reason=boundary["reason"], training_ready=cid in exported,
                   injected_component=design.get("injected"), strict_preferred_repair=None,
                   recovery_reason=None)
        repaired = {"dual_degraded": boundary}
        for role in REPAIRS:
            target = design.get("repairs", {}).get(role)
            repair_low, repair_high = (None, None)
            if target is not None:
                repaired[role] = boundaries[target]
                repair_low, repair_high = bracket_values(repaired[role])
            row.update({f"{role}_id": target, f"{role}_lambda_lower": repair_low,
                        f"{role}_lambda_upper": repair_high})
        if design["fault"] == "dual":
            comparison = compare_repairs(repaired, roles=REPAIRS)
            for role in REPAIRS:
                interval = comparison["repairs"][role]["delta_M_interval"]
                row[f"{role}_gain_lower"], row[f"{role}_gain_upper"] = interval or (None, None)
            preferred = comparison["preferred_repair"]
            row["strict_preferred_repair"] = preferred
            if not all(child in exported for child in design["repairs"].values()):
                preferred = None
            if preferred:
                count[preferred] += 1
                row["recovery_reason"] = "unique_positive_repair"
            elif not all(item["valid"] for item in repaired.values()):
                row["recovery_reason"] = "missing_boundary"
            elif not all(child in exported for child in design["repairs"].values()):
                row["recovery_reason"] = "repair_input_unqualified"
            else:
                row["recovery_reason"] = "no_strict_winner"
            count[row["recovery_reason"]] += 1
        else:
            for role in REPAIRS:
                row[f"{role}_gain_lower"] = row[f"{role}_gain_upper"] = None
        rows.append(row)
    with (output / "case1_recovery_labels.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    status = Counter(run["supply_outcome"]["state"] for run in summary["runs"])
    result = dict(manifest_id=manifest["manifest_id"], physical_configurations=len(config["configurations"]),
                  primary_configurations=len(primary), workload_families=len({row["family_id"] for row in rows}),
                  simulations={state: status[state] for state in STATES}, primary_counts=counts)
    _write_json(output / "case1_bulk_summary.json", result)
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "smoke", "pilot", "report"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.action == "prepare":
        prepare_output(output)
    elif args.action == "smoke":
        return smoke(output)
    elif args.action == "pilot":
        return pilot(output)
    else:
        report(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
