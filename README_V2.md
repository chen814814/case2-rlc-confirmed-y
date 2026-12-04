# V2 balanced Case2 confirmed-Y campaign

This version keeps the original `D:\HWC\code`, `D:\HWC\results`, and the
successful N0001 Pilot intact. It copies the private working code and model to
`D:\HWC\v2\code`, then writes all new MAT files, checkpoints, logs and merged
graphs below `D:\HWC\v2`.

The new public design includes 54 single-component, 405 two-component and
720 three-component physical candidates. Every component is sampled at mild,
moderate and stronger offsets; combinations cover both feeders and the
eight R/L/C three-component families. Candidates are interleaved across
three disjoint factor cohorts assigned to train/validation/test. Their
restoration children remain in the same cohort. The ordered pool is finite,
and only a qualified confirmed Y counts toward the 300-sample target.

The first V2 Pilot repeats **N0001** once in an independent directory and
requires the original λ interval and Y to match exactly. It then runs the
**same graph-feature extractor** as the original 24 confirmed samples on the
new independent observation **before** beginning the Y scan. This is the gate before any full run. The Pilot
will consume approximately another candidate's simulation time.

## Requirements

- The original 2026-12-04 Pilot has completed as confirmed N0001.
- MATLAB R2023b with Simulink, Simscape and Simscape Electrical, including SPS.
- A Python executable with NumPy and SciPy. The `(base)` Anaconda PowerShell
  shown previously may already provide this. Otherwise, put a Python virtual
  environment at `D:\HWC\python_venv` and install `numpy scipy` into it.
- All project files and outputs stay below `D:\HWC`. The private assets are
  read from the already prepared `D:\HWC\code` and are never published here.

## Prepare and run the Pilot

Run from **Windows PowerShell**; the public repository does not require GitHub
login. After this branch is published, use:

```powershell
$ErrorActionPreference = 'Stop'
$base = 'D:\HWC'
$zip = Join-Path $base 'source_v2.zip'
Invoke-WebRequest -UseBasicParsing `
    -Uri 'https://github.com/chen814814/case2-rlc-confirmed-y/archive/refs/heads/hwc-v2-balanced-speed.zip' `
    -OutFile $zip
Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $base 'download_v2') -Force
$source = Join-Path $base 'download_v2\case2-rlc-confirmed-y-hwc-v2-balanced-speed'
$ps = 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe'
& $ps -NoProfile -ExecutionPolicy Bypass -File (Join-Path $source 'Prepare_HWC_V2.ps1') `
    -Base $base -PublicSource $source
if ($LASTEXITCODE -ne 0) { throw 'V2 preparation failed.' }
& $ps -NoProfile -ExecutionPolicy Bypass -File (Join-Path $source 'Run_HWC_V2.ps1') `
    -Action Pilot -Base $base -MatlabExe 'E:\MATLAB2023\bin\matlab.exe'
if ($LASTEXITCODE -ne 0) { throw 'V2 Pilot or graph preflight failed. Inspect D:\HWC\v2\logs.' }
```

If Python imports fail, first find an installed Python 3.11+ and use:

```powershell
& python -m venv D:\HWC\python_venv
& D:\HWC\python_venv\Scripts\python.exe -m pip install --cache-dir D:\HWC\pip_cache `
    -r D:\HWC\v2\code\assemble_v2\requirements.txt
```

After the Pilot, inspect `D:\HWC\v2\results\pilot_verified.json` for the
original-grid/5 μs equivalence and wall time, and
`D:\HWC\v2\results\pilot_graph_verified.json` for input compatibility.
Use `-Action Plan` to audit the frozen candidate list without launching MATLAB.
It reports the number of test groups whose restoration controls are all present
in the first 276 planned states and in the full pool. The updated queue places
each test state's individual restoration controls before the base state.
Candidate IDs, factor values and cohort assignments are preserved.

After the Pilot passes, use `-Action Run` from this downloaded source. It uses
the same frozen code identity and reads previously saved MAT files under
`D:\HWC\v2`. The new launcher and scheduling code run from the download itself.

- `READY_FOR_Y_TRAINING`: the 24 original graphs and at least 276 new confirmed
  graphs passed assembly and diversity checks. The held-out localization
  evidence is still below the requested count.
- `READY_FOR_TRAINING`: graph acceptance and held-out localization counts pass.
  Defaults are at least 20 strict test groups, including at least 5 groups
  with three degraded components. These are configurable feasibility thresholds
  (`-MinStrictTest`, `-MinStrictTestTriples`), not a statistical power calculation.
- `BLOCKED`: the Y dataset has not yet passed its own assembly and diversity checks.

The ranked run continues until both targets pass or the finite candidate queue
is exhausted. A strict first place requires all individual restoration controls
and a winner interval entirely better than the base and every competing control.
Overlaps, non-improvements, missing controls, and winner frequencies are
reported in `test_rank_audit`. Only the held-out test cohort counts toward this
gate. Reused control states can be shared by test groups.

## Performance experiment and safety

The physical model, criterion, independent input excitation, common 0.1
first-loss grid, λ width ≤0.005 and 10/5 μs endpoint confirmation are
unchanged. The V2 copy keeps a compiled model in Simulink Fast Restart only
while physical parameters, protocol and step size stay fixed, and feeds the
next λ through a From Workspace signal. The Pilot requires agreement with
the already confirmed N0001 before the full run is enabled. No speedup is
claimed until the wall time is measured on this server. If Fast Restart is
unsupported by the actual model or changes the result, the Pilot blocks.
Each later candidate also runs full graph input qualification before its
high-loading boundary scan; rejected inputs stop after the two observation
MATs, avoiding a boundary run that could never yield a trainable graph.

## One versus two MATLAB processes

For a separate throughput benchmark, download this source into a fresh folder
and run the following from that folder on the MATLAB server:

```powershell
& 'D:\HWC\python_v2_venv\Scripts\python.exe' '.\assemble_v2\parallel_benchmark.py' --base 'D:\HWC' --matlab 'E:\MATLAB2023\bin\matlab.exe'
```

The benchmark selects a test triple and its three one-component restoration
controls, V0097, and one additional train single (five or six distinct states).
It first times one MATLAB process, then two processes over those same states.
Each worker receives a copy of the production code and frozen identity, and
isolates its MAT records, MATLAB preferences and generated files. The production
run can continue, although it shares CPU and memory with the benchmark.

See `D:\HWC\benchmarks\parallel_*\benchmark.json` for throughput, waveform and
feature comparison, and the triple's restoration ranking. An indeterminate
triple is reported separately from a verified strict ranking. Logs time the
`sim` call (including initialization), preparation and collection around it,
classification, and MAT writes. The benchmark uses only fresh simulation
results and does not merge them into production or launch the remaining queue.
