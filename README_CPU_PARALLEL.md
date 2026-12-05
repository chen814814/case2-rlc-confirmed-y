# Case2 V2 CPU parallel batches

This branch adds a bounded parallel production runner on top of the existing
`hwc-v2-parallel-benchmark` branch. It requires the V2 Pilot and the repository's
one-versus-two MATLAB process benchmark to pass before accepting results.
Nothing in the existing frozen `D:\HWC\v2\code` or the running serial runner
is rewritten.

## 1. Inspect the server (no simulation)

Download `Get_Case2_CPU_Info.ps1` into `D:\HWC` and execute in PowerShell:

```powershell
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\HWC\Get_Case2_CPU_Info.ps1
```

The processor name, physical and logical cores, available memory and currently
running MATLAB processes help choose the worker count. Start with two workers
only when memory and MATLAB licensing allow two simultaneous processes. A
second process can reduce throughput if the existing simulation already uses
all available CPU or memory.

## 2. Validate two processes

Run the existing `assemble_v2\parallel_benchmark.py` on this same server. It
repeats several *whole candidates* with one process and two isolated processes,
then checks waveform, endpoint, graph feature and Y agreement. Keep its
`D:\HWC\benchmarks\parallel_*\benchmark.json` report. Check `speedup > 1`
before choosing two production workers; equivalence alone does not show a
throughput benefit. The production runner requires a successful benchmark
report. Do not run the benchmark simultaneously with a serial campaign if the
purpose is to compare wall times.

## 3. Run one small production batch

Stop the existing `Run_HWC_V2.ps1 -Action Run` process cleanly and confirm it
has exited. Use the Python environment already used by V2, with NumPy and
SciPy installed. Download this branch's ZIP into a directory under `D:\HWC`,
extract it there, and use its script paths below:

```powershell
$source = 'D:\HWC\case2-rlc-confirmed-y-hwc-cpu-parallel'
$py = 'D:\HWC\python_v2_venv\Scripts\python.exe'
$report = 'D:\HWC\benchmarks\parallel_YYYYMMDD_HHMMSS_xxxxxx\benchmark.json'
& $py "$source\parallel_campaign.py" --base D:\HWC --benchmark-report $report --plan-only
& $py "$source\parallel_campaign.py" --base D:\HWC --benchmark-report $report --workers 2 --max-candidates 2
```

If the server has only one concurrent MATLAB license, use `--workers 1`. The
runner shares the production launcher mutex and stops if the serial campaign
is active. It assigns each complete candidate to exactly one worker, copying
the frozen code into `D:\HWC\parallel_campaign\<batch>\workerN\v2`.
Worker MAT files and logs stay there for audit. Each confirmed outcome is
checked using the production network feature and endpoint verifier before
copying MAT files and publishing its final outcome under `D:\HWC\v2\results`.
The label CSVs are refreshed after merge. To continue, rerun the last command;
it selects the next unfinished states. Increase `--max-candidates` only after
checking the two-state trial and available RAM.

If a worker crashes, its raw MAT files remain in its batch directory. Fix the
cause, then resume exactly that batch with `--batch` pointing to its directory:

```powershell
& $py "$source\parallel_campaign.py" --base D:\HWC --benchmark-report $report `
  --batch 'D:\HWC\parallel_campaign\BATCH_NAME'
```

The batch manifest records `RUNNING`, `WORKERS_DONE` or `MERGED`. Review worker
`matlab.log` and `matlab.stderr.log` before resuming a failure. Run the existing
V2 assembly audit after a batch to check the combined dataset and restoration
ranking. Workers never choose overlapping candidates in one batch; the mutex
also prevents a serial V2 run from starting during the batch.

## While the existing serial campaign is still running

`--stage-only` can compute a separate, small candidate batch **now** without
stopping the serial MATLAB process. It copies inputs to worker folders, starts
two new MATLAB processes, and writes results only below `D:\HWC\parallel_campaign`.
It does not edit any production MAT, outcome, label CSV, model, or checkpoint.
The workers run the frozen simulator copied from `D:\HWC\v2\code`, and check
MATLAB's resolved function path before starting. The GitHub diagnostic copy
of that simulator may differ; it is not used for these runs. The updated
serial-versus-parallel benchmark uses this same frozen simulator.
The new MATLAB processes share the machine's CPU, memory, and licenses, so the
existing run can become slower or a new process can fail to acquire a license.
This is an isolated calculation pending validation, not yet a training sample.

Inspect `D:\HWC\v2\results\progress.json` and pick a future state ID far enough
ahead of the current `candidate`. Example (only if the serial run is still well
before V0500):

```powershell
& $py "$source\parallel_campaign.py" --base D:\HWC --stage-only --start-at V0500 `
    --workers 2 --max-candidates 2 --plan-only
& $py "$source\parallel_campaign.py" --base D:\HWC --stage-only --start-at V0500 `
    --workers 2 --max-candidates 2
```

The second command prints the batch directory. If it is interrupted, rerun
with `--stage-only --batch <that-directory>` to resume cached MAT records.
Another staged batch automatically skips IDs already assigned to unfinished
batches. If the serial queue later reaches the same state before staged results
are merged, the merge detects the duplicate and stops; it never overwrites it.

After the serial process exits and the serial-versus-parallel benchmark passes,
merge the completed staged batch with the production mutex:

```powershell
& $py "$source\parallel_campaign.py" --base D:\HWC --merge-only `
    --batch 'D:\HWC\parallel_campaign\BATCH_NAME' --benchmark-report $report
```

If a staged state was already processed by the serial run, retain the staged
batch for audit; its MATs stay separate. Do not try to delete or replace the
serial outcome. Throughput measurements taken while serial jobs are active
measure a contested machine and should not be compared to an idle baseline.

## Adding verified, distant states while serial MATLAB stays running

`live_merge.py` provides a read-only preflight by default and a guarded
`--commit` step. It requires a completed isolated batch and a ranked plan that
matches the serial cursor in `progress.json`. Every staged confirmed state must
be at least 80 scheduled positions ahead, with no existing production outcome
or raw MAT. It reruns the exact graph/X and 10/5-us endpoint checks before
publication. It writes new state-specific files and outcomes atomically; the
serial campaign notices these outcomes on its next iteration and skips them
when its cursor reaches them. Its label CSVs refresh after its next candidate.

```powershell
$batch = 'D:\HWC\parallel_campaign\20261204_195741_820046'
& $py "$source\live_merge.py" --base D:\HWC --batch $batch
# Only after reviewing the preflight output:
& $py "$source\live_merge.py" --base D:\HWC --batch $batch --commit
```

For continuing two-worker batches, the script can select from the active
ranked queue at least 120 positions after the serial cursor. First run a small
batch; up to 32 candidates per invocation are supported. A new batch skips
IDs reserved by unfinished earlier parallel batches:

```powershell
& $py "$source\parallel_campaign.py" --base D:\HWC --stage-only `
    --start-ahead 120 --workers 2 --max-candidates 8 --plan-only
& $py "$source\parallel_campaign.py" --base D:\HWC --stage-only `
    --start-ahead 120 --workers 2 --max-candidates 8
```

The existing serial process cannot see a state *while* a parallel worker is
still calculating it. The large cursor gap and pre-merge checks limit overlap;
they cannot guarantee zero wasted calculations if serial unexpectedly reaches
those IDs before the parallel batch completes. For a strict zero-overlap
scheduler, the serial campaign must be restarted with shared candidate claims.

To make the two new workers move backward while the existing MATLAB worker
moves forward, add `--reverse`. With `--end-position 360`, they start at rank
position 360 and work toward the live serial cursor, keeping a 120-position
buffer. This window prioritizes states near the 300-label goal; omit the end
position to traverse all 1180 candidates from the very end. The two workers
receive alternating distinct IDs, and later batches skip earlier allocations.

```powershell
& $py "$source\parallel_campaign.py" --base D:\HWC --stage-only `
    --start-ahead 120 --reverse --end-position 360 `
    --workers 2 --max-candidates 8 --plan-only
& $py "$source\parallel_campaign.py" --base D:\HWC --stage-only `
    --start-ahead 120 --reverse --end-position 360 `
    --workers 2 --max-candidates 8
```

The reverse order may produce a triple-component state before its restoration
controls. The final labels remain independently checked, but held-out
restoration ranking becomes available only after all required controls finish.

For the full tail-to-head run, omit `--end-position`. The bounded orchestrator
below starts two CPU workers, takes 16 distinct candidates from the ranked
queue tail, waits for both, audits every confirmed Y, records terminal rejected
candidates without counting them as Y, then merges and repeats. The serial
campaign keeps its existing forward queue. Existing production outcomes and
active parallel allocations are skipped. The orchestrator stops on any failed
batch, leaving it available for inspection and resume; it never silently
advances past failed work.

```powershell
& $py "$source\reverse_campaign.py" --base D:\HWC `
    --batches 10 --candidates-per-batch 16
```

This example handles at most 160 candidates over 10 batches. Run it again for
another bounded set. The two worker processes are relaunched for each batch.
As the two fronts converge, the 120-position selection buffer and 80-position
live-merge check stop unsafe overlap. A running serial process cannot see a
parallel state before it finishes, so strict zero duplicate *calculation*
requires restarting serial with shared work claims.

### Validation boundaries

- Static Python syntax and mocked batch/merge tests can be run off the server.
- MATLAB R2023b process compatibility, memory usage, license concurrency and
  throughput must be measured on the user's server.
- Do not treat an unverified two-process run as a throughput improvement.
