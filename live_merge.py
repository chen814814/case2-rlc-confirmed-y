"""Audit and merge a completed, distant parallel batch into a live V2 queue.

The running serial MATLAB process must be well before these candidate IDs.
No existing outcome, MAT, or current model is replaced.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from parallel_campaign import (atomic_json, digest, inspect_result, merge_batch,
                               named_lock, prerequisites, production_lock,
                               read, refresh_labels)


def current_schedule(production):
    progress = read(production / "results" / "progress.json")
    current = progress.get("candidate")
    index = progress.get("candidate_index")
    if not isinstance(index, int) or index < 1 or not current:
        raise ValueError("Current serial candidate and index unavailable; abort live merge")
    matches = []
    for path in (production / "runtime" / "rank_plans").glob("restoration_*.json"):
        plan = read(path)
        ids = plan.get("candidate_ids", [])
        if len(ids) >= index and ids[index - 1] == current:
            matches.append((path, ids))
    if not matches or any(other[1] != matches[0][1] for other in matches[1:]):
        raise ValueError("Cannot uniquely match the running serial queue to a ranked schedule")
    return progress, max(matches, key=lambda item: item[0].stat().st_mtime)


def inspect_gap(production, states, minimum):
    progress, (plan_path, ids) = current_schedule(production)
    if len(set(ids)) != len(ids):
        raise ValueError("Ranked schedule repeats a candidate")
    positions = {state: index + 1 for index, state in enumerate(ids)}
    if not set(states).issubset(positions):
        raise ValueError("Staged candidates are not in the running serial schedule")
    gaps = {state: positions[state] - progress["candidate_index"] for state in states}
    if min(gaps.values()) < minimum:
        raise ValueError(f"Candidate is too close to the serial cursor: {gaps}")
    for state in states:
        if (production / "results" / "outcomes" / (state + ".json")).exists():
            raise ValueError(f"Serial production already completed {state}; keep staged audit separate")
        if list((production / "results" / "raw").glob(state + "__*.mat")):
            raise ValueError(f"Serial production may have started {state}; raw MAT already exists")
    return {"serial": progress["candidate"], "serial_index": progress["candidate_index"],
            "schedule": str(plan_path), "gaps": gaps}


def prevalidate(allocations, roots, production, source):
    # Apply exactly the graph/X and 10/5-us endpoint verifier used in assembly.
    sys.path.insert(0, str(production / "code" / "assemble_v2"))
    from assemble import FEATURE_OPTIONS, new_sample

    protocol = read(production / "code" / "data" / "protocol.json")
    findings = {}
    for ids, root in zip(allocations, roots):
        for state in ids:
            outcome, _ = inspect_result(root, state)
            if outcome["status"] == "confirmed":
                new_sample(outcome, root, protocol["nominal"], protocol["observation"], FEATURE_OPTIONS)
                findings[state] = {"status": "confirmed", "Y": outcome["Y"],
                                   "lambda_low": outcome["lambda_low"],
                                   "lambda_high": outcome["lambda_high"]}
            elif outcome["status"] == "rejected":
                if not outcome.get("reason") or outcome.get("Y") not in (None, [], ""):
                    raise ValueError(f"{state}: rejected outcome has an invalid reason or Y")
                findings[state] = {"status": "rejected", "reason": outcome["reason"]}
            else:
                raise ValueError(f"{state}: not a terminal outcome")
    return findings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("D:/HWC"))
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--min-gap", type=int, default=80)
    p.add_argument("--commit", action="store_true", help="Publish audited outcomes to live production")
    args = p.parse_args()
    if sys.platform != "win32":
        p.error("Run on the Windows MATLAB server")
    if args.min_gap < 80:
        p.error("Live merge requires at least 80 scheduled candidates of separation")
    base = args.base.resolve()
    source = Path(__file__).resolve().parent
    production = prerequisites(base, source, None, require_benchmark=False)
    batch = args.batch.resolve(strict=True)
    if base / "parallel_campaign" not in batch.parents:
        raise ValueError("Batch must be under D:\\HWC\\parallel_campaign")
    manifest_path = batch / "batch.json"
    manifest = read(manifest_path)
    if manifest.get("status") != "WORKERS_DONE" or not manifest.get("isolated"):
        raise ValueError("A complete isolated batch is required")
    if manifest.get("production_identity") != digest(production / "results" / "identity.json"):
        raise ValueError("Frozen production identity has changed")
    simulator = production / "code" / "development" / "case2" / "rlc" / "case2_rlc_simulate.m"
    if manifest.get("simulator_sha256") != digest(simulator):
        raise ValueError("Frozen production simulator has changed")
    allocations = manifest["allocations"]
    states = [item for group in allocations for item in group]
    if not states or len(set(states)) != len(states):
        raise ValueError("Missing or duplicate batch states")
    roots = [batch / f"worker{i}" / "v2" for i in range(1, len(allocations) + 1)]
    # Mutex is shared by live-merge invocations, never with running serial MATLAB.
    with named_lock("Global\\Case2RLC_HWC_LiveMerge"):
        gap = inspect_gap(production, states, args.min_gap)
        findings = prevalidate(allocations, roots, production, source)
        print("SERIAL GAP:", gap, flush=True)
        print("AUDITED CANDIDATES:", findings, flush=True)
        if not args.commit:
            print("READ_ONLY: no production files changed", flush=True)
            return
        inspect_gap(production, states, args.min_gap)
        merged = merge_batch(allocations, roots, production, source)
        try:
            with production_lock():
                refresh_labels(production)
        except RuntimeError:
            print("Serial MATLAB is active; it will refresh label CSVs after its next candidate", flush=True)
        # MATLAB's running serial campaign refreshes labels after its next candidate.
        manifest.update(status="MERGED", merged=merged, live_merge_audit=gap,
                        live_merge_findings=findings)
        atomic_json(manifest_path, manifest)
        print(f"LIVE_MERGE_COMPLETE: {merged} outcomes; serial process still running", flush=True)


if __name__ == "__main__":
    main()
