# Audit and compare the confirmed Case2 Y snapshot

Run this **on the MATLAB server** while the three-worker simulation continues.
It does not invoke MATLAB or modify `D:\HWC\v2`. It snapshots the *currently
published confirmed* outcomes; later completed candidates belong to a future
snapshot. The first stage rereads each new observation and original-grid/5 us
endpoint with the frozen server-side assembler, checks the original 24 graph
schema, verifies all finite features and Y intervals, and blocks on any
confirmed outcome that fails. No weak or excluded Y enters the snapshot.

The candidate generator has three disjoint factor cohorts, with a base state
and its individual restoration controls assigned together. Use
`--split-policy exact811` to select the largest **exact** 8:1:1 subset from
these frozen cohorts. The audit reports every qualified but omitted sample;
none is relabelled, moved across a restoration cohort, or deleted from the
live campaign. It prefers complete strict restoration groups and preserves
the original 24 samples. Omitted candidates can be used in a later run.
The default `frozen` mode uses every qualified sample and reports its actual
ratio (which can differ from 8:1:1). All four models use the same snapshot.

The architectures are the original Case2 pilot's MLP, QuantityGNN (QGNN),
MechanismGNN (MGNN), and BalancedMechanismGNN (BMGNN). BMGNN only balances
observed strict restoration winners in the **training** split. Graph input is
the independent small-perturbation observation of the *degraded* state.
The rank head predicts six restoration gains, but only genuinely changed
components with **confirmed individual restoration controls** are supervised
and scored. The current experiment evaluates two- and three-component groups,
not a fictional six-way ground truth. A gain is `Y_base - Y_restored`, so a
larger predicted value is a better restoration. Strict test Top-1 counts only
nonoverlapping measured Y intervals; ambiguous and incomplete groups have
separate counts. Y midpoint MAE is descriptive because a measured boundary
is an interval; interval MAE is the primary Y measure.

## Server commands (no ZIP)

Use another Windows PowerShell window; leave the simulation window alone.
These commands download only two source files into `D:\HWC\analysis_code`:

```powershell
$ErrorActionPreference = 'Stop'
$base = 'D:\HWC'
$code = Join-Path $base 'analysis_code'
New-Item -ItemType Directory -Force -Path $code | Out-Null
$root = 'https://raw.githubusercontent.com/chen814814/case2-rlc-confirmed-y/analysis-current-confirmed/diagnostics'
$curl = "$env:WINDIR\System32\curl.exe"
foreach ($name in @('compare_current.py','current_models.py')) {
    & $curl -fL --retry 3 --output (Join-Path $code $name) "$root/$name"
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $name" }
}
$py = 'D:\HWC\python_v2_venv\Scripts\python.exe'
& $py -c 'import numpy, scipy, torch; print("training dependencies available")'
if ($LASTEXITCODE -ne 0) { throw 'Python training dependencies missing in D:\HWC\python_v2_venv.' }
& $py (Join-Path $code 'compare_current.py') --base $base --device cpu --split-policy exact811
if ($LASTEXITCODE -ne 0) { throw 'Audit or comparison blocked; inspect D:\HWC\analysis\current_*.' }
```

If `torch` is missing, install it into the existing V2 environment from pip
(`& $py -m pip install --cache-dir D:\HWC\pip_cache torch`). This is a Python
dependency, not another Case2 code or simulation ZIP. For GPU training, install
a PyTorch build compatible with the server driver and pass `--device cuda`.
The small graph models often run faster on CPU.

The output directory is printed as `REPORT_DIRECTORY`. It contains:

- `audit.json`: source SHA256 hashes, verified count, frozen split, strict rank
  evidence, and all observation/endpoint provenance;
- `snapshot.npz` and `confirmed_outcomes.json`: reproducible inputs;
- `train_only_normalization.npz`: scalers fitted on training cases only;
- `MLP_seed*/`, `QGNN_seed*/`, `MGNN_seed*/`, `BMGNN_seed*/`:
  checkpoint, validation history, held-out predictions and measured ranking;
- `comparison.json`: four-model means across the same three seeds, held-out
  interval MAE and measured strict Top-1 with its denominator.

If dependencies are unavailable **after** the audit, run the same script with
`--resume --output D:\HWC\analysis\current_YYYYMMDD_HHMMSS` to reuse that
verified frozen snapshot. This does not rescan the running simulation.
