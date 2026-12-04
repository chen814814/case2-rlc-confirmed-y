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
Only then run `-Action Run` using the same V2 script. The run can be stopped
and resumed with the same command. It automatically retries additional
candidates if a confirmed Y fails graph extraction. It reports
`READY_FOR_TRAINING` only when the 24 originals and at least 276 new confirmed
Y labels pass feature assembly, physical cohort splits, numerical checks and
minimum diversity checks. Otherwise it reports `BLOCKED` with reasons. A
strict restoration first place is calculated only if the base and all
single-component restored children have confirmed, nonoverlapping Y intervals;
the true winner distribution is reported, never forced.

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
