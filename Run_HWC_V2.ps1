param(
    [ValidateSet('Pilot','Run','Status','Assemble')][string]$Action = 'Pilot',
    [string]$Base = 'D:\HWC',
    [string]$MatlabExe = 'E:\MATLAB2023\bin\matlab.exe',
    [string]$PythonExe = ''
)
$ErrorActionPreference = 'Stop'
$v2 = Join-Path $Base 'v2'
$runner = Join-Path $v2 'code\Run_HWC.ps1'
if (-not (Test-Path -LiteralPath $runner)) {
    throw 'Prepare v2 first using Prepare_HWC_V2.ps1.'
}
if ($Action -eq 'Status') {
    & (Join-Path $v2 'code\Monitor_HWC.ps1') -Base $v2
    return
}
if (-not $PythonExe) {
    $localPython = Join-Path $Base 'python_venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $localPython) { $PythonExe = $localPython }
    else {
        $found = Get-Command python.exe -ErrorAction SilentlyContinue
        if ($found) { $PythonExe = $found.Source }
    }
}
if (-not $PythonExe -or -not (Test-Path -LiteralPath $PythonExe)) {
    throw 'Python with numpy and scipy is required to verify the exact graph inputs before Run.'
}
$preflight = 'import sys,numpy,scipy; from scipy.integrate import cumulative_trapezoid; from scipy.signal import lsim; assert sys.version_info >= (3,11); print(sys.version.split()[0], numpy.__version__, scipy.__version__)'
& $PythonExe -c $preflight
if ($LASTEXITCODE -ne 0) {
    throw "Python preflight failed before MATLAB simulation. Use Python 3.11+ with numpy and scipy; interpreter: $PythonExe"
}
$env:HWC_PYTHON_EXE = $PythonExe
$assembly = Join-Path $v2 'code\assemble_v2\assemble.py'
if (-not (Test-Path -LiteralPath $assembly)) { throw "Missing $assembly" }
if ($Action -eq 'Run' -and -not (Test-Path -LiteralPath (Join-Path $v2 'results\pilot_verified.json'))) {
    throw 'The N0001 equivalence Pilot has not passed. Do not run the full campaign.'
}
if ($Action -eq 'Run' -and -not (Test-Path -LiteralPath (Join-Path $v2 'results\pilot_graph_verified.json'))) {
    throw 'Pilot graph feature assembly has not passed. Do not start full Run.'
}
if ($Action -eq 'Assemble') {
    & $PythonExe $assembly --base $Base
    if ($LASTEXITCODE -ne 0) { throw "Dataset BLOCKED; inspect $v2\results\assembly_status.json" }
    return
}
$maxPasses = 1
if ($Action -eq 'Run') { $maxPasses = 1180 }
for ($pass = 0; $pass -lt $maxPasses; $pass++) {
    $before = @(Get-ChildItem -LiteralPath (Join-Path $v2 'results\outcomes') `
        -Filter '*.json' -File -ErrorAction SilentlyContinue).Count
    & 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -NoProfile `
        -ExecutionPolicy Bypass -File $runner -Action $Action -Base $v2 -MatlabExe $MatlabExe
    if ($LASTEXITCODE -ne 0) {
        throw "V2 $Action failed. Inspect $v2\logs; saved MAT files remain available."
    }
    if ($Action -eq 'Pilot') {
        & $PythonExe $assembly --base $Base --pilot
        if ($LASTEXITCODE -ne 0) { throw "V2 Pilot graph check BLOCKED; inspect $v2\results\assembly_status.json" }
        return
    }
    & $PythonExe $assembly --base $Base
    if ($LASTEXITCODE -eq 0) { return }
    $statusPath = Join-Path $v2 'results\assembly_status.json'
    if (-not (Test-Path -LiteralPath $statusPath)) { throw 'Graph assembly failed without a status file.' }
    $status = Get-Content -LiteralPath $statusPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $after = @(Get-ChildItem -LiteralPath (Join-Path $v2 'results\outcomes') `
        -Filter '*.json' -File -ErrorAction SilentlyContinue).Count
    if (-not $status.retryable -or $after -le $before) {
        throw "Dataset BLOCKED; inspect $statusPath. Existing MAT files are preserved."
    }
    Write-Host "Trainable graph target pending; resuming finite candidate queue. Details: $statusPath"
}
throw 'V2 finite candidate pool exhausted before training dataset passed acceptance.'
