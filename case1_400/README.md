# Case 1: 400-state single-bus CPL study

This public delivery contains the Case 1 run and comparison source. The
experimental design and Simulink settings come from the private Case 1
study at commit `f09212c0500e101341bfd7b865c33f599d5ca169`. Three original
model binaries are read from a local copy and checked against their pinned
Git LFS object digests. The launcher operates in its own release folder and
writes experiments to `D:\HWC\case1`.

## Run on the Windows server

Use MATLAB R2023b with Simulink and Simscape Electrical Specialized Power
Systems. The virtual environment already used for Case 2 can be reused
if it has Python 3.11+, NumPy, SciPy and PyTorch. Parallel Computing Toolbox
enables two process workers; `-Workers 1` also works.

```powershell
& .\Run_Case1_400.ps1 -Action Pilot
& .\Run_Case1_400.ps1 -Action Run
```

Use `-ModelRoot 'E:\my_constant_power_load'` if automatic model discovery
does not find the local project. The root has these three actual model
files, with their original relative paths:

- `CPL/cpl_harness.slx`
- `development/common/CPL_Load_Lib.slx`
- `development/case1/models/Case1_Single_CPL_Instability.slx`

`-Matlab` and `-Python` override the executable paths. `-Action Prepare`
creates only the manifest. `Pilot` verifies the 13 baseline traces for
the 450 W family, then runs that family's remaining grid points (169
total including the baseline). Check `PILOT_OK` before running the bulk
campaign. `-Action Run -WallHours 8` pauses scheduling on a soft wall
budget and finishes the active simulations. Repeat the same command on
the same release and output directory to resume. If MATLAB reports a
stale executor lock after a forced stop, verify all previous MATLAB
workers are gone before removing that lock directory.

## Design and outputs

- 40 base-load families from 333 W to 450 W. Each family has four
  single-degradation and six double-degradation primary states, plus its
  nominal and two auxiliary control states. Across all families this
  gives **400 primary states and 520 unique physical configurations**.
  The 13-point fixed loading grid has **6,760 simulation jobs** in total.
- A 2% preliminary pulse excites the measured response. Graph inputs
  come from the pre-loading window of the independent `lambda=1`
  baseline, pooled to one graph per configuration in the comparison.
  The Case 1 80 V / 95% service check is assessed after loading.
- The first observed failure on a confirmed passing prefix supplies
  the loading interval and `Y = 2 / (lambda_lo + lambda_hi)`.
  These are Case 1 fixed-grid brackets at 10 microseconds. Unresolved
  outcomes retain their reasons and do not enter the training set.
- A double-degradation repair is scored only if the measured restoration
  interval establishes a unique improvement over the base state and
  the other repair. Controls come from the same load family. For
  single-degradation states the injected identity is the localization
  truth; the two repair candidates are line damping and bus capacitance.
- The planned split is 32/4/4 whole families (320/40/40 primary states
  before filtering). The comparison trains MLP, QGNN, MGNN and BMGNN
  for five fixed seeds, selects checkpoints on validation Y, and reports
  held-out interval/midpoint MAE and single/double/combined Top-1. Models
  predict a repair score by neutralizing the corresponding measured
  equation residual in the baseline graph, following the Case 1 feature
  intervention. The actual restored simulation provides scoring truth.
- Under `bulk400_v1`, see `case1_pilot_summary.json`,
  `case1_bulk_summary.json`, `case1_recovery_labels.csv` and
  `comparison/comparison.json`. `-Action Report` recomputes the data
  audit from saved results and `-Action Train` reruns the comparison
  from the saved graph export. Finished model/seed results can be reused.
