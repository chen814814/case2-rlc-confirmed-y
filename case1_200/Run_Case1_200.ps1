[CmdletBinding()]
param(
    [ValidateSet('Prepare','Pilot','Run','Report','Train')]
    [string]$Action = 'Pilot',
    [string]$Base = 'D:\HWC\case1',
    [string]$ModelRoot = '',
    [string]$Matlab = 'E:\MATLAB2023\bin\matlab.exe',
    [string]$Python = '',
    [ValidateRange(1,2)][int]$Workers = 2,
    [ValidateRange(0,10000)][double]$WallHours = 0
)

$ErrorActionPreference = 'Stop'
$source = $PSScriptRoot
$Base = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Base)
$hwc = Split-Path -Parent $Base
$out = Join-Path $Base 'bulk200_v1'
$fit = Join-Path $out 'comparison'
$logs = Join-Path $Base 'logs'
$tempDir = Join-Path $Base 'temp'
$manifest = Join-Path $out 'manifest.json'
$pilot = Join-Path $out 'case1_pilot_summary.json'
$assets = [ordered]@{
    'CPL\cpl_harness.slx' = '08bf289d308e8aaab8e1cd2c87426eabd5604f9ab4fb28b84f79e19a9977e87a'
    'development\common\CPL_Load_Lib.slx' = 'f31a99d7a86f598f883898f6180810b21b3bd818c71526d36c0c56735c8928fb'
    'development\case1\models\Case1_Single_CPL_Instability.slx' = '5b938eb3ef12dbde099063425d19651ef474f2d4130adc9be3e66942c28cabe6'
}

function Test-ModelFiles([string]$Folder) {
    if (-not $Folder -or -not (Test-Path -LiteralPath $Folder -PathType Container)) { return $false }
    foreach ($relative in $assets.Keys) {
        $file = Join-Path $Folder $relative
        if (-not (Test-Path -LiteralPath $file -PathType Leaf) -or
            (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $assets[$relative]) {
            return $false
        }
    }
    return $true
}

function Install-LocalModels {
    if (Test-ModelFiles $source) { return }
    $candidates = @($ModelRoot, (Join-Path $Base 'assets'), (Join-Path $hwc 'my_constant_power_load'),
                    (Join-Path $hwc 'case1-bulk-400'), (Join-Path $hwc 'case1-bulk-400-run'),
                    $hwc, 'D:\my_constant_power_load', 'E:\my_constant_power_load',
                    (Join-Path $env:USERPROFILE 'case1-bulk-400'),
                    (Join-Path $env:USERPROFILE 'Desktop\my_constant_power_load'),
                    (Join-Path $env:USERPROFILE 'Downloads\my_constant_power_load'))
    if (-not $ModelRoot) {
        $candidates += @(Get-ChildItem -LiteralPath $hwc -Directory -ErrorAction SilentlyContinue |
            ForEach-Object { $_.FullName })
    }
    $previousSource = Join-Path $Base 'source'
    if (Test-Path -LiteralPath $previousSource -PathType Container) {
        $candidates += @(Get-ChildItem -LiteralPath $previousSource -Directory |
            ForEach-Object { Join-Path $_.FullName 'case1_400' })
    }
    $found = $candidates | Where-Object { Test-ModelFiles $_ } | Select-Object -First 1
    if (-not $found) {
        $names = $assets.Keys -join ', '
        throw "The original Case 1 model binaries were not found. Set -ModelRoot to the local project with these exact files: $names. Git LFS pointer files cannot simulate."
    }
    Write-Host "Using local Case 1 model assets: $found"
    foreach ($relative in $assets.Keys) {
        $target = Join-Path $source $relative
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
        Copy-Item -LiteralPath (Join-Path $found $relative) -Destination $target -Force
    }
    if (-not (Test-ModelFiles $source)) { throw 'Model copy verification failed.' }
}

function Invoke-Case1Python {
    & $Python @args
    if ($LASTEXITCODE -ne 0) { throw "Python exited $LASTEXITCODE for $($args -join ' ')" }
}

function Invoke-Case1Matlab([string]$Stage, [string]$Options, [int]$Count) {
    $qSource = $source.Replace("'", "''")
    $qManifest = $manifest.Replace("'", "''")
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
    $log = Join-Path $logs "$Stage-$stamp.log"
    $cmd = "cd('$qSource'); assert(strcmp(version('-release'),'2023b'),'Case 1 requires MATLAB R2023b'); assert(~isempty(which('sps_lib')),'Missing Specialized Power Systems library'); "
    $cmd += "addpath(fullfile(pwd,'development','dataset')); w=$Count; if w==2 && ~license('test','Distrib_Computing_Toolbox'), fprintf('Using one worker: no Parallel Computing Toolbox license.\n'); w=1; end; "
    $cmd += "run_dataset_jobs('$qManifest','Workers',w,'ReportEvery',25$Options);"
    Write-Host "MATLAB $Stage log: $log"
    & $Matlab -wait -logfile $log -batch $cmd
    if ($LASTEXITCODE -ne 0) { throw "MATLAB exited $LASTEXITCODE. See $log" }
}

function Invoke-Case1Pilot {
    & $Python -m dataset_tools.case1_bulk smoke --output $out
    $smoke = $LASTEXITCODE
    if ($smoke -eq 2) {
        Invoke-Case1Matlab 'smoke' ",'Family','case1_p450','BaselineOnly',true" 1
        & $Python -m dataset_tools.case1_bulk smoke --output $out
        $smoke = $LASTEXITCODE
    }
    if ($smoke -ne 0) { throw 'The 13 baseline smoke cases did not all pass.' }
    Invoke-Case1Matlab 'pilot' ",'Family','case1_p450'" $Workers
    Invoke-Case1Python -m dataset_tools.case1_bulk pilot --output $out
}

if (-not $Python) {
    foreach ($candidate in @((Join-Path $hwc 'trial_training_venv\Scripts\python.exe'),
                              (Join-Path $hwc 'python_v2_venv\Scripts\python.exe'))) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { $Python = $candidate; break }
    }
    if (-not $Python) { $Python = (Get-Command python.exe -ErrorAction Stop).Source }
}
New-Item -ItemType Directory -Force -Path $Base, $out, $logs, $tempDir | Out-Null
$lock = [System.IO.File]::Open((Join-Path $Base 'launcher.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = $tempDir
$env:TMP = $tempDir
Push-Location -LiteralPath $source
try {
    Invoke-Case1Python -c 'import sys, numpy, scipy; assert sys.version_info >= (3, 11); print(sys.version.split()[0], numpy.__version__, scipy.__version__)'
    if ($Action -in @('Prepare','Pilot','Run')) {
        Invoke-Case1Python -m dataset_tools.case1_bulk prepare --output $out
    }
    if ($Action -in @('Pilot','Run')) {
        if (-not (Test-Path -LiteralPath $Matlab -PathType Leaf)) {
            $Matlab = (Get-Command $Matlab -ErrorAction Stop).Source
        }
        Install-LocalModels
        $pilotData = if (Test-Path -LiteralPath $pilot) {
            Get-Content -LiteralPath $pilot -Raw -Encoding UTF8 | ConvertFrom-Json
        }
        if ($Action -eq 'Pilot' -or -not $pilotData -or $pilotData.status -ne 'PILOT_OK' -or
            $pilotData.manifest_id -ne (Get-Content -LiteralPath $manifest -Raw -Encoding UTF8 | ConvertFrom-Json).manifest_id) {
            Invoke-Case1Pilot
        }
    }
    if ($Action -eq 'Run') {
        $seconds = if ($WallHours -eq 0) { 'Inf' } else {
            ($WallHours * 3600).ToString('G', [System.Globalization.CultureInfo]::InvariantCulture)
        }
        Invoke-Case1Matlab 'bulk' ",'WallTimeSeconds',$seconds" $Workers
        $report = Get-Content -LiteralPath (Join-Path $out 'matlab_run_report.json') -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($report.remaining_eligible -gt 0) {
            Write-Host "Batch paused with $($report.remaining_eligible) jobs left. Repeat -Action Run to resume."
            return
        }
    }
    if ($Action -in @('Report','Run')) {
        Invoke-Case1Python -m dataset_tools.case1_bulk report --output $out
    }
    if ($Action -in @('Train','Run')) {
        Invoke-Case1Python -c 'import torch; print(torch.__version__)'
        Invoke-Case1Python -m dataset_tools.case1_compare --source $out --output $fit
        Write-Host "Comparison: $fit\comparison.json"
    }
    Write-Host "Case 1 output: $out"
}
finally {
    Pop-Location
    $lock.Dispose()
}
