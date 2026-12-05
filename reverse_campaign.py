"""Run bounded reverse CPU batches, auditing and merging each finished batch."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys


def command(python, script, *args):
    lines = []
    with subprocess.Popen([str(python), str(script), *map(str, args)],
                          text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line)
        code = process.wait()
    if code:
        raise RuntimeError(f"{script.name} failed; outputs remain available, see log above")
    return "".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("D:/HWC"))
    parser.add_argument("--batches", type=int, default=1)
    parser.add_argument("--candidates-per-batch", type=int, default=16)
    parser.add_argument("--start-ahead", type=int, default=120)
    parser.add_argument("--end-position", type=int,
                        help="Optional ranked end position; omit for entire candidate pool")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("Run on the Windows MATLAB server")
    if not 1 <= args.batches <= 100 or not 2 <= args.candidates_per_batch <= 32:
        parser.error("Choose 1-100 batches with 2-32 candidates per batch")
    if args.start_ahead < 120:
        parser.error("Keep at least 120 ranked positions ahead of live serial")
    source = Path(__file__).resolve().parent
    base = args.base.resolve()
    options = ("--base", base, "--stage-only", "--start-ahead", args.start_ahead,
               "--reverse", "--workers", 2, "--max-candidates", args.candidates_per_batch)
    if args.end_position:
        options += ("--end-position", args.end_position)
    for batch_number in range(1, args.batches + 1):
        print(f"REVERSE BATCH {batch_number}/{args.batches}", flush=True)
        output = command(sys.executable, source / "parallel_campaign.py", *options)
        if "No unfinished states in the candidate pool" in output:
            print("No remaining candidates in the requested reverse window", flush=True)
            break
        match = re.search(r"^Batch: (.+?); allocations:", output, flags=re.MULTILINE)
        if not match:
            raise RuntimeError("Worker batch finished without a batch path; inspect output")
        batch = Path(match.group(1))
        if not (batch / "batch.json").is_file():
            raise RuntimeError(f"Missing batch manifest: {batch}")
        command(sys.executable, source / "live_merge.py", "--base", base,
                "--batch", batch, "--commit")
        print(f"BATCH_MERGED: {batch}", flush=True)


if __name__ == "__main__":
    main()
