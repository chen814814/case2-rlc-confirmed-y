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

### Validation boundaries

- Static Python syntax and mocked batch/merge tests can be run off the server.
- MATLAB R2023b process compatibility, memory usage, license concurrency and
  throughput must be measured on the user's server.
- Do not treat an unverified two-process run as a throughput improvement.
