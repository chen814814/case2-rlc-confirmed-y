# Case2 RLC: fresh confirmed Y campaign (MATLAB R2023b)

This public repository contains the **new campaign code** and is anonymously
downloadable. The user's archived Case2 model, APN dependencies, original
24 labels and candidate pool are delivered separately as the private
`HWC_Case2_Required_Assets.zip`. Once copied to the server, all code, model
files, checkpoints, raw simulations, logs, and exports live below `D:\HWC`.
`Run_HWC.ps1` also starts MATLAB with its working directory, session temp,
preferences, Simulink cache, and code generation under `D:\HWC\runtime`.
The MATLAB R2023b installation can remain on another drive. MATLAB's own
installation and Windows system files are outside this project tree.
No GitHub account or Python installation is needed on the server.

**Scope:** independently generate up to 176 *new* confirmed 2 ms loading
boundary labels, alongside the 24 previously audited confirmed labels.
The old 82 missing-Y targets are not scheduled. A finite set of 481 candidate
physical states excludes the 131 distinct physical states listed in the
available old manifests. One candidate finishes its independent observation
and complete Y boundary before the next candidate begins.

## Required products

MATLAB R2023b with **Simulink**, **Simscape**, and **Simscape Electrical**.
MATLAB R2023b by itself is insufficient. The pilot checks these products
before simulating. Ensure you have enough disk space for many full-rate MAT
files; raw output is retained so accepted labels can be independently audited.

## Bootstrap on the empty server

First obtain the private assets ZIP linked in the delivery message and copy it
to **`D:\HWC\HWC_Case2_Required_Assets.zip`** (browser download, USB, or
another private transfer). The ZIP contains the Case2 model, prior labels,
and APN assets with their MathWorks redistribution notice. Then open
**Windows PowerShell** (not PowerShell ISE) and paste this once. GitHub
access is anonymous and downloads the new campaign code.

```powershell
$ErrorActionPreference = 'Stop'
$base = 'D:\HWC'
New-Item -ItemType Directory -Force -Path $base | Out-Null
$zip = Join-Path $base 'source.zip'
Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/chen814814/case2-rlc-confirmed-y/archive/refs/heads/main.zip' -OutFile $zip
Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $base 'download') -Force
$source = Join-Path $base 'download\case2-rlc-confirmed-y-main'
if (-not (Test-Path -LiteralPath (Join-Path $source 'Run_HWC.ps1'))) { throw 'Download is incomplete; stop here.' }
Move-Item -LiteralPath $source -Destination (Join-Path $base 'code')
& 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -NoProfile -ExecutionPolicy Bypass -File 'D:\HWC\code\Bootstrap_HWC.ps1'
& 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -NoProfile -ExecutionPolicy Bypass -File 'D:\HWC\code\Run_HWC.ps1' -Action Pilot
```

`Bootstrap_HWC.ps1` verifies the checksum of the private asset ZIP and the
archived Simulink model. It will stop if the ZIP was not copied to `D:\HWC`.
It also fetches the official MathWorks APN R2023b tag `23.2.3.5`, verifies its
archive checksum, and restores only the missing `.mat` and `.ssc` inputs from
that tag. The private Case2 model and existing APN files are not replaced.
If an older bootstrap stopped at `com_bus.mat`, download and run
`Repair_HWC_APN_Assets.ps1` before retrying Pilot. This repair refuses to
alter an existing simulation campaign and archives a preflight-only identity.

The **Pilot** tries the first *new* candidate. It can end with a rejected
candidate; that is useful diagnostic evidence. Do not interpret a saved MAT
as a confirmed Y. If the pilot works and the logs show correct 10/5 us
observation and bracket endpoint checks, start the full finite campaign:

```powershell
& 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -NoProfile -ExecutionPolicy Bypass -File 'D:\HWC\code\Run_HWC.ps1' -Action Run
```

After an outage or a normal interruption, run the same `-Action Run` command.
Completed raw MAT files and terminal candidate outcomes are reused. If MATLAB
is installed outside its usual directory, add
`-MatlabExe 'C:\path\to\MATLAB\R2023b\bin\matlab.exe'`.

Monitor from a second PowerShell, without interrupting the simulator:

```powershell
& 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -NoProfile -ExecutionPolicy Bypass -File 'D:\HWC\code\Monitor_HWC.ps1'
```

## What counts as confirmed

For each new physical state, two independent +3% load-pulse observations at
10 us and 5 us must pass physics, numerical agreement, and feature checks.
The input observation is distinct from the higher-load Y tests. Starting at
lambda 1.0, the original common 0.1 grid is tested in order up to the first
failure. A candidate failing at 1.0 or lacking a failure by 2.25 is rejected.
The pass/fail pair is bisected to width at most 0.005. Both endpoints are
rerun at 5 us and must agree with 10 us on the combined steady, original-grid
transient-envelope, and 22.4 V / 5 ms early-duration criteria, with the
numerical tolerances frozen in `data/protocol.json` and the source code.
Unknown results or timestep disagreements are rejected, not relabeled as
failures. `Y=2/(lambda_low+lambda_high)` only for accepted endpoints.

`D:\HWC\results\progress.json` and `Monitor_HWC.ps1` count **terminal
confirmed labels**, not how many MAT files have appeared. The files
`confirmed_new.csv` and `confirmed_combined.csv` list the new labels and old
24 labels separately; the original 24 were audited on the previous machine.
Raw new observations and loading tests stay under `results\raw`.
The original 24 network inputs are also supplied as
`data\old_confirmed_24_graphs.npz` for the later merge on a Python training
machine; this file is not required to run MATLAB simulations.

This campaign is finite: it stops after 176 newly confirmed labels or after
the 481 candidate states are exhausted. The result may contain fewer than
200 confirmed labels. A full feature-assembly and grouped-split audit must
still run before declaring the merged dataset **ready for network training**;
MATLAB alone on the server does not provide the existing Python/PyTorch
network environment. Keep the `D:\HWC` directory for that later audit.

## Licenses and provenance

The modified Case2 model and original APN assets in the private ZIP derive
from the MathWorks Aircraft Power Network example. After unpacking, see
`development/case2/Aircraft_Power_Network/LICENSE.md` for the redistribution
conditions, including use only with MathWorks products and services. The
original model SHA-256 is
`add124e6d36d097fa76973d5a0e62f3afea9ef509263435f548df5a151e1ae92`.
The 24 seed labels come from the accepted December 2026 Case2 RLC audit;
the source metadata in `data/old_confirmed_24.json` records their physical
states and brackets. The new campaign does not overwrite the old dataset.
