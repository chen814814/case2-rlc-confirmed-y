"""Run a bounded Case2 V2 CPU batch in isolated MATLAB processes.

Only a complete candidate is transferred to the frozen production dataset.
The existing Run_HWC.ps1 mutex excludes a concurrent serial production run.
"""
from __future__ import annotations

import argparse
import csv
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@contextmanager
def named_lock(name):
    """Use the serial campaign mutex for merges, a distinct staging mutex for staging."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateMutexW(None, False, name)
    if not handle:
        raise OSError(ctypes.get_last_error(), "Cannot acquire production mutex")
    result = kernel.WaitForSingleObject(handle, 0)
    if result not in (0, 0x80):
        kernel.CloseHandle(handle)
        raise RuntimeError("The serial Case2 campaign or another parallel batch is running")
    try:
        yield
    finally:
        kernel.ReleaseMutex(handle)
        kernel.CloseHandle(handle)


def production_lock():
    return named_lock("Global\\Case2RLC_HWC_ConfirmedY")


def prerequisites(base, source, report, require_benchmark=True):
    production = base / "v2"
    for item in ("identity.json", "pilot_verified.json", "pilot_graph_verified.json"):
        if not (production / "results" / item).is_file():
            raise ValueError(f"V2 Pilot missing: {item}")
    if not (source / "campaign_v2" / "hwc_run.m").is_file():
        raise ValueError("Download the complete hwc-cpu-parallel source archive")
    simulator = production / "code" / "development" / "case2" / "rlc" / "case2_rlc_simulate.m"
    if not simulator.is_file():
        raise ValueError(f"Frozen V2 simulator missing: {simulator}")
    if digest(source / "assemble_v2" / "rlc_features.py") != digest(production / "code" / "assemble_v2" / "rlc_features.py"):
        raise ValueError("Frozen graph feature code differs")
    if require_benchmark:
        if report is None or not report.is_file() or base / "benchmarks" not in report.resolve().parents:
            raise ValueError("Supply a benchmark.json under D:\\HWC\\benchmarks")
        verified = read(report)
        if verified.get("status") not in ("COMPARABLE_STRICT_TRIPLE", "EQUIVALENT_BUT_STRICT_TRIPLE_UNVERIFIED"):
            raise ValueError("Serial versus two-process quality benchmark has not passed")
        if verified.get("quality", {}).get("max_normalized_waveform_delta") is None:
            raise ValueError("Benchmark lacks waveform comparison")
    return production


def select_states(production, maximum, start_at=None, start_ahead=None,
                  reverse=False, end_position=None):
    pool = read(production / "code" / "data" / "candidates.json")
    if pool.get("schema") != "hwc_candidate_pool_v2":
        raise ValueError("Unexpected candidate schema")
    outcomes = production / "results" / "outcomes"
    reserved = set()
    for batch in (production.parent / "parallel_campaign").glob("*/batch.json"):
        manifest = read(batch)
        if manifest.get("status") in ("RUNNING", "WORKERS_DONE"):
            reserved.update(state for group in manifest.get("allocations", []) for state in group)
    candidates = pool["candidates"]
    if start_ahead is not None:
        from live_merge import current_schedule

        progress, (_, order) = current_schedule(production)
        lookup = {row["id"]: row for row in candidates}
        upper = end_position if end_position is not None else len(order)
        candidates = [lookup[state] for state in order[
            progress["candidate_index"] + start_ahead - 1:upper]]
    if start_at is not None:
        positions = [i for i, row in enumerate(candidates) if row["id"] == start_at]
        if not positions:
            raise ValueError(f"Candidate ID does not exist: {start_at}")
        candidates = candidates[positions[0]:]
    if reverse:
        candidates = list(reversed(candidates))
    return [row["id"] for row in candidates if row["id"] != "N0001"
            and row["id"] not in reserved
            and not (outcomes / (row["id"] + ".json")).exists()][:maximum]


def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def prepare_worker(batch, number, ids, production):
    folder = batch / f"worker{number}"
    root = folder / "v2"
    manifest = folder / "worklist.json"
    if root.exists():
        if not manifest.exists() or read(manifest) != ids:
            raise ValueError(f"Worklist changed for {folder}; choose the original batch")
        if digest(root / "results" / "identity.json") != digest(production / "results" / "identity.json"):
            raise ValueError(f"Frozen code identity changed for {folder}")
    else:
        root.mkdir(parents=True)
        shutil.copytree(production / "code", root / "code")
        (root / "results").mkdir()
        shutil.copy2(production / "results" / "identity.json", root / "results" / "identity.json")
        for name in ("temp", "cache", "codegen", "matlab_prefs_R2023b"):
            (root / "runtime" / name).mkdir(parents=True)
        (root / "benchmark.marker").touch()
        atomic_json(manifest, ids)
    simulator = Path("development/case2/rlc/case2_rlc_simulate.m")
    if digest(root / "code" / simulator) != digest(production / "code" / simulator):
        raise ValueError("Worker simulator differs from frozen production code")
    return root, manifest


def launch_workers(batch, allocations, production, source, matlab, python):
    tasks = []
    try:
        for index, ids in enumerate(allocations, 1):
            root, manifest = prepare_worker(batch, index, ids, production)
            log = root.parent / "matlab.log"
            entry = source / "campaign_v2"
            runner = entry / "hwc_run.m"
            simulator_dir = root / "code" / "development" / "case2" / "rlc"
            simulator = simulator_dir / "case2_rlc_simulate.m"
            command = (f"addpath({quote(entry)},'-begin');"
                       f"addpath({quote(simulator_dir)},'-begin');"
                       f"assert(strcmpi(which('hwc_run'),{quote(runner)}),'Entry point shadowed');"
                       f"assert(strcmpi(which('case2_rlc_simulate'),{quote(simulator)}),"
                       f"'Frozen V2 simulator was shadowed');"
                       f"Simulink.fileGenControl('set','CacheFolder',{quote(root / 'runtime' / 'cache')},"
                       f"'CodeGenFolder',{quote(root / 'runtime' / 'codegen')},'createDir',true);"
                       f"hwc_run({quote(root)},Inf,'','',{quote(manifest)});")
            temporary = str(root / "runtime" / "temp")
            env = dict(os.environ, TEMP=temporary, TMP=temporary, TMPDIR=temporary,
                       MATLAB_PREFDIR=str(root / "runtime" / "matlab_prefs_R2023b"),
                       HWC_PYTHON_EXE=str(python))
            stdout = log.open("wb")
            stderr = log.with_suffix(".stderr.log").open("wb")
            try:
                process = subprocess.Popen([str(matlab), "-wait", "-batch", command],
                                           cwd=root, env=env, stdout=stdout, stderr=stderr)
            finally:
                stdout.close()
                stderr.close()
            tasks.append((process, log, root))
            print(f"Worker {index}: {ids}; log {log}", flush=True)
        while True:
            states = [proc.poll() for proc, _, _ in tasks]
            if any(value not in (None, 0) for value in states):
                raise RuntimeError("A MATLAB worker failed; inspect worker*/matlab.log")
            if all(value == 0 for value in states):
                break
            time.sleep(2)
    finally:
        for proc, _, _ in tasks:
            if proc.poll() is None:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return [root for _, _, root in tasks]


def inspect_result(root, state):
    result_path = root / "results" / "outcomes" / (state + ".json")
    if not result_path.is_file():
        raise ValueError(f"Missing completed outcome: {result_path}")
    outcome = read(result_path)
    if outcome.get("state_id") != state or outcome.get("status") not in ("confirmed", "rejected"):
        raise ValueError(f"Invalid terminal outcome: {result_path}")
    raw = list((root / "results" / "raw").glob(state + "__*.mat"))
    if not raw or any(not item.is_file() or item.stat().st_size == 0 for item in raw):
        raise ValueError(f"Missing raw records: {state}")
    for group in ("observation_paths", "endpoint_paths"):
        for value in outcome[group]:
            path = Path(value)
            if path.parent != root / "results" / "raw" or path.name not in {p.name for p in raw}:
                raise ValueError(f"Untrusted path in outcome: {value}")
    if outcome["status"] == "confirmed":
        if len(outcome["observation_paths"]) != 2 or len(outcome["endpoint_paths"]) != 4:
            raise ValueError(f"Incomplete boundary or observation: {state}")
        if not (outcome["lambda_low"] < outcome["lambda_high"] and
                outcome["lambda_high"] - outcome["lambda_low"] <= .005000001):
            raise ValueError(f"Invalid boundary interval: {state}")
        if abs(outcome["Y"] - 2 / (outcome["lambda_low"] + outcome["lambda_high"])) > 1e-10:
            raise ValueError(f"Incorrect Y: {state}")
        qualified = read(root / "results" / "qualification_results" / (state + ".json"))
        if qualified.get("state_id") != state or qualified.get("passed") is not True:
            raise ValueError(f"Graph qualification missing or failed: {state}")
    return outcome, raw


def copy_unique(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if digest(source) != digest(dest):
            raise ValueError(f"Existing output differs: {dest}")
        return
    temporary = dest.with_name(dest.name + ".parallel_tmp")
    shutil.copy2(source, temporary)
    if digest(source) != digest(temporary):
        raise IOError(f"Incomplete copy: {source}")
    os.replace(temporary, dest)


def relocate(value, old, new):
    if isinstance(value, dict):
        return {key: relocate(item, old, new) for key, item in value.items()}
    if isinstance(value, list):
        return [relocate(item, old, new) for item in value]
    if isinstance(value, str) and value.lower().startswith(str(old).lower() + os.sep):
        return str(new / value[len(str(old)) + 1:])
    return value


def merge_batch(allocations, roots, production, source):
    # Validate *every* candidate before writing a terminal outcome.
    sys.path.insert(0, str(production / "code" / "assemble_v2"))
    from assemble import FEATURE_OPTIONS, new_sample

    protocol = read(production / "code" / "data" / "protocol.json")
    staged = []
    for ids, root in zip(allocations, roots):
        for state in ids:
            outcome, raw = inspect_result(root, state)
            dest = production / "results" / "outcomes" / (state + ".json")
            if outcome["status"] == "confirmed":
                # Reapply the production X/Y audit to worker MAT files before publication.
                new_sample(outcome, root, protocol["nominal"], protocol["observation"], FEATURE_OPTIONS)
            translated = relocate(outcome, root, production)
            if dest.exists():
                if read(dest) != translated:
                    raise ValueError(f"Production outcome already differs: {dest}")
                continue
            staged.append((state, root, translated, raw))
    for state, root, outcome, raw in staged:
        for item in raw:
            copy_unique(item, production / "results" / "raw" / item.name)
        for sub in ("qualification", "qualification_results"):
            item = root / "results" / sub / (state + ".json")
            if item.is_file():
                target = production / "results" / sub / item.name
                translated = relocate(read(item), root, production)
                if target.exists() and read(target) != translated:
                    raise ValueError(f"Existing qualification differs: {target}")
                if not target.exists():
                    atomic_json(target, translated)
        atomic_json(production / "results" / "outcomes" / (state + ".json"), outcome)
    return len(staged)


def refresh_labels(production):
    results = production / "results"
    old = read(production / "code" / "data" / "old_confirmed_24.json")
    new = sorted((read(path) for path in (results / "outcomes").glob("*.json")),
                 key=lambda row: row["state_id"])
    new = [row for row in new if row["status"] == "confirmed"]
    fields = ("source", "state_id", "protocol_key", "lambda_low", "lambda_high",
              "Y", "observation_dt1_mat", "observation_dt2_mat")
    for name, include_old in (("confirmed_new.csv", False), ("confirmed_combined.csv", True)):
        target = results / name
        temporary = target.with_name(target.name + ".parallel_tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            if include_old:
                for row in old:
                    writer.writerow(("original", row["physical_hash"], row["protocol_key"],
                                     row["lambda_low"], row["lambda_high"], row["Y"], "", ""))
            for row in new:
                writer.writerow(("new", row["state_id"], row["protocol_key"],
                                 row["lambda_low"], row["lambda_high"], row["Y"],
                                 *row["observation_paths"]))
        os.replace(temporary, target)
    print(f"Confirmed V2 states: {len(new)}; saved label CSVs under {results}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("D:/HWC"))
    parser.add_argument("--matlab", type=Path, default=Path("E:/MATLAB2023/bin/matlab.exe"))
    parser.add_argument("--benchmark-report", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--max-candidates", type=int, default=4)
    parser.add_argument("--batch", type=Path, help="Resume a previously interrupted batch")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--stage-only", action="store_true",
                        help="Run isolated workers while serial production continues; never merge")
    parser.add_argument("--merge-only", action="store_true",
                        help="Merge a completed staged batch after serial production exits")
    parser.add_argument("--start-at", help="First candidate ID for a new isolated batch, e.g. V0500")
    parser.add_argument("--start-ahead", type=int,
                        help="Select unfinished states this many ranked positions after the live serial cursor")
    parser.add_argument("--reverse", action="store_true",
                        help="Select from the end of the ranked serial schedule towards its cursor")
    parser.add_argument("--end-position", type=int,
                        help="Last ranked position to work on, inclusive (e.g. 360 for the first 360 states)")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("Run on the Windows MATLAB server")
    if not 1 <= args.max_candidates <= 32:
        parser.error("Choose 1 to 32 complete candidates per invocation")
    if args.stage_only and args.merge_only:
        parser.error("Choose either --stage-only or --merge-only")
    if args.start_ahead is not None and (args.start_ahead < 120 or args.start_at):
        parser.error("Use --start-ahead 120 or greater, without --start-at")
    if args.reverse and (not args.stage_only or args.start_ahead is None or args.batch):
        parser.error("--reverse requires a new --stage-only batch with --start-ahead")
    if args.end_position is not None and (not args.reverse or args.end_position < 1):
        parser.error("--end-position must be positive and used with --reverse")
    if args.merge_only and not args.batch:
        parser.error("--merge-only requires --batch")
    if args.stage_only and not args.batch and not (args.start_at or args.start_ahead):
        parser.error("New isolated batches require --start-ahead 120 or --start-at")
    base = args.base.resolve()
    source = Path(__file__).resolve().parent
    production = prerequisites(base, source, args.benchmark_report,
                               require_benchmark=not args.stage_only)
    if args.plan_only:
        print(json.dumps(dict(next_states=select_states(production, args.max_candidates,
                                                        args.start_at, args.start_ahead,
                                                        args.reverse, args.end_position),
                              workers=args.workers, logical_processors=os.cpu_count()), indent=2))
        return
    matlab = args.matlab.resolve(strict=True)
    with named_lock("Global\\Case2RLC_HWC_ParallelStaging") if args.stage_only else production_lock():
        if args.batch:
            batch = args.batch.resolve(strict=True)
            if base / "parallel_campaign" not in batch.parents:
                raise ValueError("Batch must be inside D:\\HWC\\parallel_campaign")
            manifest = read(batch / "batch.json")
            if manifest["production_identity"] != digest(production / "results" / "identity.json"):
                raise ValueError("Production identity changed")
            frozen = production / "code" / "development" / "case2" / "rlc" / "case2_rlc_simulate.m"
            if manifest.get("simulator_sha256") != digest(frozen):
                raise ValueError("Frozen V2 simulator changed since this batch began")
            allocations = manifest["allocations"]
        else:
            states = select_states(production, args.max_candidates, args.start_at,
                                   args.start_ahead, args.reverse, args.end_position)
            if not states:
                print("No unfinished states in the candidate pool")
                return
            allocations = [states[i::args.workers] for i in range(args.workers)]
            allocations = [ids for ids in allocations if ids]
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            batch = base / "parallel_campaign" / stamp
            batch.mkdir(parents=True)
            manifest = dict(schema="hwc_parallel_batch_v1", allocations=allocations,
                            production_identity=digest(production / "results" / "identity.json"),
                            simulator_sha256=digest(production / "code" / "development" / "case2" / "rlc" / "case2_rlc_simulate.m"),
                            status="RUNNING", isolated=args.stage_only)
            atomic_json(batch / "batch.json", manifest)
        print(f"Batch: {batch}; allocations: {allocations}", flush=True)
        if manifest["status"] == "MERGED":
            print("Already merged")
            return
        if manifest["status"] not in ("RUNNING", "WORKERS_DONE"):
            raise ValueError("Unknown batch status")
        if args.merge_only and manifest["status"] != "WORKERS_DONE":
            raise ValueError("Staged workers have not finished; resume with --stage-only")
        if not args.stage_only and manifest.get("isolated") and not args.merge_only:
            raise ValueError("An isolated batch requires --merge-only and a passed benchmark")
        if manifest["status"] == "RUNNING":
            roots = launch_workers(batch, allocations, production, source, matlab, Path(sys.executable))
            manifest["status"] = "WORKERS_DONE"
            atomic_json(batch / "batch.json", manifest)
        else:
            roots = [batch / f"worker{i}" / "v2" for i in range(1, len(allocations) + 1)]
        if args.stage_only:
            print(f"STAGED_ONLY: {batch}; no production outcome or MAT files modified", flush=True)
            return
        merged = merge_batch(allocations, roots, production, source)
        refresh_labels(production)
        manifest.update(status="MERGED", merged=merged)
        atomic_json(batch / "batch.json", manifest)
        print(f"Merged {merged} complete outcomes into {production / 'results'}", flush=True)


if __name__ == "__main__":
    main()
