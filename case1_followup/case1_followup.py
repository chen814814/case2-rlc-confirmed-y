"""Confirm Case 1 supply boundaries for the old audit and a frozen new holdout."""

import argparse
from collections import Counter
from datetime import datetime
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys


OLD_IDS = tuple(f"case1_p{power}_r{r}_c{c}" for power, pairs in (
    (444, ((1, 2), (2, 3))),
    (348, ((1, 2), (2, 1), (2, 3), (3, 2))),
) for r, c in pairs)
NEW_POWERS = (339, 357, 375, 393, 411, 429, 447)
SEED = 20261208
TARGET_WIDTH = 0.005
FINE_TS = 5e-6
MAX_ROUNDS = 8
REPAIRS = ("restore_line_damping", "restore_bus_capacitance")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value, *, freeze=False):
    if freeze and path.exists():
        if read(path) != value:
            raise ValueError(f"Existing campaign plan differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_holdout(original):
    import numpy as np

    cfg = original["config"]
    template = [state for state in cfg["configurations"] if state["family_id"] == "case1_p450"]
    original_powers = {state["params"]["P"] for state in cfg["configurations"]}
    if len(template) != 13 or original_powers.intersection(NEW_POWERS):
        raise ValueError("Unexpected original Case 1 design, or holdout powers already in use")
    rng = np.random.default_rng(SEED)
    states, primary = {}, {}
    for power in NEW_POWERS:
        family = f"case1_p{power}"
        rs = np.round([.072, .083, .090] + rng.uniform(-.002, .002, 3), 6).tolist()
        cdc = np.round([.00350, .00390, .00425] + rng.uniform(-.00015, .00015, 3), 8).tolist()
        for state in template:
            ref = state["id"]
            cid = ref.replace("case1_p450", family, 1)
            r, c = (int(level[1:]) for level in cid.split("_")[-2:])
            params = dict(state["params"], P=power)
            if r:
                params["Rs"] = rs[r - 1]
            if c:
                params["Cdc"] = cdc[c - 1]
            states[cid] = dict(state, id=cid, family_id=family, params=params)
            if ref in cfg["primary"]:
                entry = dict(cfg["primary"][ref])
                if entry["fault"] == "dual":
                    entry["repairs"] = {role: child.replace("case1_p450", family, 1)
                                        for role, child in entry["repairs"].items()}
                primary[cid] = entry
    if len(primary) != 70 or Counter(x["fault"] for x in primary.values())["dual"] != 42:
        raise ValueError("Unexpected holdout size")
    return states, primary


def make_batch(folder, points, states, protocol, original, split):
    jobs = []
    for cid, load in points:
        state = states[cid]
        key = hashlib.sha256(f"{cid}:{load.hex()}".encode()).hexdigest()[:16]
        jobs.append(dict(id=f"{key}_observation", configuration_id=cid, case="case1",
                         family_id=state["family_id"], split=split[state["family_id"]],
                         multiplier=load, variant="observation",
                         params=dict(state["params"], P=state["params"]["P"] * load),
                         injected_mechanisms=state.get("injected_mechanisms"), protocol=protocol))
    identity = json.dumps(jobs, sort_keys=True, allow_nan=False).encode()
    manifest = dict(schema_version=1, manifest_id=hashlib.sha256(identity).hexdigest(), jobs=jobs,
                    graph_schema=original["graph_schema"], output_directory=str(folder))
    write(folder / "manifest.json", manifest, freeze=True)
    return manifest


def run_batch(folder, manifest, source, matlab, workers, fingerprint):
    report_path = folder / "matlab_run_report.json"
    report = read(report_path) if report_path.is_file() else {}
    if (report.get("manifest_id") == manifest["manifest_id"] and report.get("remaining_eligible") == 0
            and report["attempted"] + report["skipped"] == len(manifest["jobs"])
            and all((folder / "raw" / (job["id"] + ".mat")).is_file() for job in manifest["jobs"])):
        print(f"{folder.name}: reusing {len(manifest['jobs'])} simulations", flush=True)
        return

    log = folder / datetime.now().strftime("matlab-%Y%m%d_%H%M%S_%f.log")
    mfile = str(folder / "manifest.json").replace("'", "''")
    root = str(source).replace("'", "''")
    command = (
        f"cd('{root}'); "
        "assert(strcmp(version('-release'),'2023b'),'Case 1 requires R2023b'); "
        "assert(~isempty(which('sps_lib')),'Missing Specialized Power Systems library'); "
        "addpath(fullfile(pwd,'development','dataset')); "
        "fp=dataset_execution_fingerprint(pwd,'case1'); "
        f"assert(strcmp(fp.sha256,'{fingerprint}'),'Case 1 model/adapter differs from the original run'); "
        f"w={workers}; "
        "if w==2 && ~license('test','Distrib_Computing_Toolbox'), "
        "fprintf('Using one worker: no Parallel Computing Toolbox license.\\n'); w=1; end; "
        f"run_dataset_jobs('{mfile}','Workers',w,'ReportEvery',25);"
    )
    print(f"{folder.name}: {len(manifest['jobs'])} simulations, log {log}", flush=True)
    subprocess.run([str(matlab), "-wait", "-logfile", str(log), "-batch", command],
                   cwd=source, check=True)
    report = read(report_path)
    if (report["manifest_id"] != manifest["manifest_id"] or report["remaining_eligible"]
            or report["attempted"] + report["skipped"] != len(manifest["jobs"])):
        raise RuntimeError(f"Incomplete MATLAB batch: {log}")


def read_outcomes(folder, manifest, fingerprint, selected=None):
    from dataset_tools.pipeline import _read_record, _supply_outcome

    outcomes = {}
    for job in manifest["jobs"]:
        point = job["configuration_id"], job["multiplier"]
        if selected is not None and point not in selected:
            continue
        raw = _read_record(folder, job, manifest["manifest_id"])
        if raw["status"] == "missing":
            raise FileNotFoundError(f"{folder / 'raw' / (job['id'] + '.mat')}")
        if raw["execution_fingerprint"] != fingerprint:
            raise ValueError(f"Different Case 1 model/adapter for {job['id']} in {folder}")
        try:
            assessment = _supply_outcome(raw, job)
        except (KeyError, ValueError, IndexError):
            assessment = dict(state="unknown", reason="invalid_supply_trace")
        outcomes[point] = dict(assessment, job_id=job["id"], manifest_id=manifest["manifest_id"])
    if selected is not None and outcomes.keys() != selected:
        raise ValueError("The recorded original grid does not contain all requested endpoints")
    return outcomes


def input_coverage(archive, quality):
    import numpy as np

    if not archive.is_file() and quality["exports"]["case1"]["samples"] == 0:
        return set(), set()
    with np.load(archive, allow_pickle=False) as x:
        if (x["manifest_id"].item() != quality["manifest_id"]
                or x["execution_fingerprint"].item() != quality["execution_fingerprints"]["case1"]
                or x["Y_names"].tolist() != ["Y"]):
            raise ValueError(f"Observation export does not match the campaign: {archive}")
        observed = set(x["configuration_id"].tolist())
        paired = set(x["virtual_configuration_id"][x["virtual_mask"].all(axis=1)].tolist())
    return observed, paired


def refine(folder, coarse_boundaries, simulate):
    """Bisect an observed pass/fail interval, then verify both endpoints at 5 us."""
    bounds = {}
    for cid, record in coarse_boundaries.items():
        bracket = record["lambda_bracket"] if record["valid"] else None
        bounds[cid] = dict(status="bisect" if bracket else "coarse_" + record["reason"],
                           coarse_bracket=bracket, refined_bracket=bracket, lambda_bracket=None)
    for iteration in range(1, MAX_ROUNDS + 1):
        points = []
        for cid, row in bounds.items():
            if row["status"] == "bisect":
                lo, hi = row["refined_bracket"]
                if hi - lo > TARGET_WIDTH:
                    points.append((cid, (lo + hi) / 2))
        if not points:
            break
        name = f"b{iteration:02d}"
        results = simulate(folder / name, points)
        for cid, mid in points:
            row, outcome = bounds[cid], results[cid, mid]
            lo, hi = row["refined_bracket"]
            if outcome["state"] == "pass":
                row["refined_bracket"] = [mid, hi]
            elif outcome["state"] == "fail":
                row["refined_bracket"] = [lo, mid]
            else:
                row.update(status="unresolved_midpoint", problem=dict(stage=name, load=mid, **outcome))

    points = []
    for cid, row in bounds.items():
        if row["status"] == "bisect":
            lo, hi = row["refined_bracket"]
            if hi - lo <= TARGET_WIDTH:
                points.extend(((cid, lo), (cid, hi)))
            else:
                row["status"] = "refinement_budget_exhausted"
    if points:
        fine = simulate(folder / "dt5", points, FINE_TS)
        for cid, lo in points[::2]:
            row = bounds[cid]
            hi = row["refined_bracket"][1]
            a, b = fine[cid, lo], fine[cid, hi]
            row["fine_endpoints"] = [dict(load=lo, **a), dict(load=hi, **b)]
            if a["state"] == "pass" and b["state"] == "fail":
                row.update(status="confirmed", lambda_bracket=[lo, hi])
            elif "unknown" in (a["state"], b["state"]):
                row["status"] = "unresolved_fine_endpoint"
            else:
                row["status"] = "timestep_disagreement"
    return bounds


def save_holdout_features(folder, coarse_archive, bounds):
    import numpy as np

    if not coarse_archive.is_file():
        return None
    with np.load(coarse_archive, allow_pickle=False) as source:
        arrays = {name: source[name] for name in source.files}
    brackets = [bounds[cid]["lambda_bracket"] for cid in arrays["configuration_id"]]
    arrays["Y"] = np.asarray([2 / sum(b) if b else np.nan for b in brackets]).reshape(-1, 1)
    arrays["Y_mask"] = np.isfinite(arrays["Y"])
    arrays["Y_source"] = np.where(arrays["Y_mask"], "confirmed_10us_5us", "missing")
    target = folder / "confirmed_features.npz"
    temporary = target.with_suffix(".pending.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(target)
    return target.name


def summarize(folder, plan, bounds, observed, paired, archive):
    from dataset_tools.case1_bulk import compare_repairs

    rows = []
    for cid, design in plan["primary"].items():
        bracket = bounds[cid]["lambda_bracket"]
        row = dict(configuration_id=cid, family_id=plan["states"][cid]["family_id"],
                   fault=design["fault"], y=2 / sum(bracket) if bracket else None,
                   lambda_lower=bracket[0] if bracket else None,
                   lambda_upper=bracket[1] if bracket else None, boundary_status=bounds[cid]["status"],
                   accepted_y=bracket is not None and cid in observed, paired_virtual_input=cid in paired,
                   injected_component=design.get("injected"), strict_preferred_repair=None,
                   recovery_reason="single_fault", scorable=False)
        for role in REPAIRS:
            child = design.get("repairs", {}).get(role)
            result = bounds.get(child)
            restored = result["lambda_bracket"] if result else None
            row.update({f"{role}_id": child, f"{role}_lambda_lower": restored[0] if restored else None,
                        f"{role}_lambda_upper": restored[1] if restored else None,
                        f"{role}_boundary_status": result["status"] if result else None})
        if design["fault"] == "dual":
            children = design["repairs"]
            truth = {"dual_degraded": bounds[cid], **{role: bounds[child] for role, child in children.items()}}
            winner = compare_repairs(truth, REPAIRS)["preferred_repair"]
            if not all(record["lambda_bracket"] for record in truth.values()):
                row["recovery_reason"] = "missing_confirmed_boundary"
            elif not all(child in observed for child in children.values()):
                row["recovery_reason"] = "repair_input_unqualified"
            elif winner is None:
                row["recovery_reason"] = "no_strict_winner"
            else:
                row.update(strict_preferred_repair=winner, recovery_reason="unique_positive_repair")
        row["scorable"] = bool(row["accepted_y"] and row["paired_virtual_input"]
                               and (row["injected_component"] or row["strict_preferred_repair"]))
        rows.append(row)
    result = dict(cohort=plan["cohort"], planned_primary=len(rows), physical_states=len(bounds),
                  accepted_y=sum(row["accepted_y"] for row in rows),
                  dual_total=sum(row["fault"] == "dual" for row in rows),
                  dual_scorable=sum(row["fault"] == "dual" and row["scorable"] for row in rows),
                  single_scorable=sum(row["fault"] != "dual" and row["scorable"] for row in rows),
                  scorable_dual_winners=Counter(row["strict_preferred_repair"] for row in rows
                                                if row["strict_preferred_repair"] and row["scorable"]),
                  dual_outcome_counts=Counter(row["recovery_reason"] for row in rows if row["fault"] == "dual"),
                  boundary_counts=Counter(row["status"] for row in bounds.values()))
    if plan["cohort"] == "holdout7":
        result["gap_to_20_new_dual"] = max(0, 20 - result["dual_scorable"])
        result["gap_to_30_new_dual"] = max(0, 30 - result["dual_scorable"])
        result["confirmed_features"] = archive
    write(folder / "boundaries.json", bounds)
    path = folder / "sample_audit.csv"
    temporary = path.with_suffix(".pending")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    write(folder / "followup_summary.json", result)
    print(json.dumps(result, indent=2), flush=True)
    print(f"Output: {folder}", flush=True)


def run(base, source, matlab, workers, cohort):
    from dataset_tools.case1_bulk import load_manifest
    from dataset_tools.pipeline import assemble, family_split

    old = base / "bulk200_v1"
    original = load_manifest(old)
    split = family_split(original["config"]["configurations"])
    quality = read(old / "labels_and_quality.json")
    if quality["manifest_id"] != original["manifest_id"]:
        raise ValueError("Original Case 1 quality report and manifest differ")
    fingerprint = quality["execution_fingerprints"]["case1"]
    if len(fingerprint) != 64 or any(ch not in "0123456789abcdef" for ch in fingerprint):
        raise ValueError("Invalid original Case 1 fingerprint")
    protocol = original["config"]["protocol"]
    if protocol["Ts"] != 1e-5:
        raise ValueError("Expected original Case 1 data at 10 us")
    folder = base / "boundary_followup_v1" / cohort
    if cohort == "old_review":
        primary = {cid: original["config"]["primary"][cid] for cid in OLD_IDS}
        needed = set(primary)
        needed.update(child for design in primary.values() for child in design["repairs"].values())
        states = {s["id"]: s for s in original["config"]["configurations"] if s["id"] in needed}
        if len(states) != 16 or any(split[s["family_id"]] != "test" for s in states.values()):
            raise ValueError("The six original test cases do not map to the expected 16 physical states")
    else:
        states, primary = prepare_holdout(original)
        split = {s["family_id"]: "test" for s in states.values()}
    plan = dict(cohort=cohort, old_manifest_id=original["manifest_id"], model_fingerprint=fingerprint,
                states=states, primary=primary, split=split, protocol=protocol,
                coarse_grid=original["config"]["lambdas"], target_width=TARGET_WIDTH,
                fine_ts=FINE_TS, max_rounds=MAX_ROUNDS, holdout_seed=SEED if cohort == "holdout7" else None)
    write(folder / "plan.json", plan, freeze=True)
    print(f"{cohort}: {len(primary)} primary configurations, {len(states)} physical states", flush=True)

    if cohort == "old_review":
        coarse = {cid: quality["boundaries"][cid] for cid in states}
        points = {(cid, load) for cid, b in coarse.items() if b["valid"] for load in b["lambda_bracket"]}
        original_outcomes = read_outcomes(old, original, fingerprint, points)
        for cid, boundary in coarse.items():
            if boundary["valid"]:
                lo, hi = boundary["lambda_bracket"]
                if (original_outcomes[cid, lo]["state"], original_outcomes[cid, hi]["state"]) != ("pass", "fail"):
                    raise ValueError(f"Original summary endpoints do not match raw data for {cid}")
        observed, paired = input_coverage(old / "case1_static.npz", quality)
    else:
        grid = [(cid, float(load)) for load in plan["coarse_grid"] for cid in states]
        coarse_dir = folder / "coarse"
        manifest = make_batch(coarse_dir, grid, states, protocol, original, split)
        run_batch(coarse_dir, manifest, source, matlab, workers, fingerprint)
        coarse_quality = assemble(coarse_dir / "manifest.json")
        if coarse_quality["execution_fingerprints"]["case1"] != fingerprint:
            raise ValueError("New holdout used a different model/adapter from the original Case 1 dataset")
        observed, paired = input_coverage(coarse_dir / "case1_static.npz", coarse_quality)
        coarse = coarse_quality["boundaries"]

    def simulate(directory, points, ts=protocol["Ts"]):
        manifest = make_batch(directory, points, states, dict(protocol, Ts=ts), original, split)
        run_batch(directory, manifest, source, matlab, workers, fingerprint)
        return read_outcomes(directory, manifest, fingerprint)

    bounds = refine(folder, coarse, simulate)
    archive = None
    if cohort == "holdout7":
        archive = save_holdout_features(folder, coarse_dir / "case1_static.npz", bounds)
    summarize(folder, plan, bounds, observed, paired, archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--matlab", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--cohort", choices=("old_review", "holdout7"), required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    run(args.base.resolve(), source, args.matlab.resolve(), args.workers, args.cohort)


if __name__ == "__main__":
    main()
