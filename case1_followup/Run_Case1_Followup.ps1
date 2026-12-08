[CmdletBinding()]
param(
    [ValidateSet('ReviewOld','NewTest')]
    [string]$Action = 'ReviewOld',
    [string]$Base = 'D:\HWC\case1',
    [string]$Source = '',
    [string]$Matlab = 'E:\MATLAB2023\bin\matlab.exe',
    [string]$Python = '',
    [ValidateRange(1,2)][int]$Workers = 2
)

$ErrorActionPreference = 'Stop'
$Base = (Resolve-Path -LiteralPath $Base).Path
if (-not $Source) {
    $Source = Join-Path $Base 'source_200\case2-rlc-confirmed-y-bb68ea90b3a1c76e058d464883ba57128d40608e\case1_200'
}
$required = @(
    'development\dataset\run_dataset_jobs.m',
    'dataset_tools\case1_bulk.py',
    'CPL\cpl_harness.slx',
    'development\common\CPL_Load_Lib.slx',
    'development\case1\models\Case1_Single_CPL_Instability.slx'
)
foreach ($relative in $required) {
    $path = Join-Path $Source $relative
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing original Case 1 source or model: $path" }
}
if (-not (Test-Path -LiteralPath $Matlab -PathType Leaf)) { throw "MATLAB executable not found: $Matlab" }
if (-not $Python) {
    $hwc = Split-Path -Parent $Base
    foreach ($relative in @('trial_training_venv\Scripts\python.exe','python_v2_venv\Scripts\python.exe')) {
        $path = Join-Path $hwc $relative
        if (Test-Path -LiteralPath $path -PathType Leaf) { $Python = $path; break }
    }
    if (-not $Python) { $Python = (Get-Command python.exe -ErrorAction Stop).Source }
}

$cohort = 'old_review'
if ($Action -eq 'NewTest') { $cohort = 'holdout7' }
$tempDir = Join-Path $Base 'temp'
New-Item -ItemType Directory -Force -Path $tempDir | Out-Null
$lock = [System.IO.File]::Open((Join-Path $Base 'launcher.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    $env:TEMP = $tempDir
    $env:TMP = $tempDir
    $script = Join-Path $PSScriptRoot 'case1_followup.py'
    & $Python '-B' '-u' $script '--base' $Base '--source' $Source '--matlab' $Matlab '--workers' $Workers '--cohort' $cohort
    if ($LASTEXITCODE -ne 0) { throw "Case 1 follow-up exited $LASTEXITCODE. See $Base\boundary_followup_v1\$cohort" }
}
finally {
    $lock.Dispose()
}
