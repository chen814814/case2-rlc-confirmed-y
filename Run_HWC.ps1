param(
    [ValidateSet('Pilot','Run','Status')][string]$Action = 'Pilot',
    [string]$Base = 'D:\HWC',
    [string]$MatlabExe = '',
    [string]$RankCampaignDirectory = '',
    [string]$RankPlan = '',
    [string]$RankCheck = ''
)
$ErrorActionPreference = 'Stop'
$code = Join-Path $Base 'code'
if (-not (Test-Path -LiteralPath (Join-Path $code 'campaign\hwc_run.m'))) {
    throw "Missing campaign source under $code. Follow README.md bootstrap commands."
}
if ($Action -eq 'Status') {
    & (Join-Path $code 'Monitor_HWC.ps1') -Base $Base
    return
}
if (-not $MatlabExe) {
    $command = Get-Command matlab.exe -ErrorAction SilentlyContinue
    if ($command) { $MatlabExe = $command.Source }
    else { $MatlabExe = 'C:\Program Files\MATLAB\R2023b\bin\matlab.exe' }
}
if (-not (Test-Path -LiteralPath $MatlabExe)) {
    throw "MATLAB R2023b executable not found: $MatlabExe. Set -MatlabExe to its full path."
}
# A named OS mutex is released on normal exit, crash, or power loss.
$mutex = New-Object System.Threading.Mutex($false, 'Global\Case2RLC_HWC_ConfirmedY')
$held = $false
try {
    $held = $mutex.WaitOne(0)
    if (-not $held) { throw 'Campaign already running. Use -Action Status in another PowerShell.' }
    foreach ($folder in @('logs', 'runtime\temp', 'runtime\cache',
                          'runtime\codegen', 'runtime\matlab_prefs_R2023b')) {
        New-Item -ItemType Directory -Force -Path (Join-Path $Base $folder) | Out-Null
    }
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $log = Join-Path $Base ("logs\hwc_{0}_{1}.log" -f $Action.ToLowerInvariant(), $stamp)
    $errlog = Join-Path $Base ("logs\hwc_{0}_{1}.stderr.log" -f $Action.ToLowerInvariant(), $stamp)
    $limit = 'Inf'
    if ($Action -eq 'Pilot') { $limit = '1' }
    $quotedBase = $Base.Replace("'", "''")
    $quotedCode = (Join-Path $code 'campaign').Replace("'", "''")
    $invokeCampaign = "hwc_run('$quotedBase',$limit);"
    if ($RankCampaignDirectory -or $RankPlan -or $RankCheck) {
        if ($Action -ne 'Run' -or -not ($RankCampaignDirectory -and $RankPlan -and $RankCheck)) {
            throw 'Rank plan, campaign directory and checker must all be supplied for Run.'
        }
        $rankRunner = Join-Path $RankCampaignDirectory 'hwc_run.m'
        foreach ($file in @($rankRunner, $RankPlan, $RankCheck)) {
            if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing rank input: $file" }
        }
        $rankDirectory = $RankCampaignDirectory.Replace("'", "''")
        $rankRunner = $rankRunner.Replace("'", "''")
        $rankPlanMatlab = $RankPlan.Replace("'", "''")
        $rankCheckMatlab = $RankCheck.Replace("'", "''")
        $invokeCampaign = "addpath('$rankDirectory','-begin'); assert(strcmpi(which('hwc_run'),'$rankRunner'),'Ranked campaign entry point was shadowed'); hwc_run('$quotedBase',$limit,'$rankPlanMatlab','$rankCheckMatlab');"
    }
    $commandText = "cd('$quotedBase'); addpath('$quotedCode'); assert(startsWith(lower(tempdir),lower(fullfile('$quotedBase','runtime','temp'))),'MATLAB tempdir is outside HWC'); assert(startsWith(lower(prefdir),lower(fullfile('$quotedBase','runtime','matlab_prefs_R2023b'))),'MATLAB prefdir is outside HWC'); Simulink.fileGenControl('set','CacheFolder',fullfile('$quotedBase','runtime','cache'),'CodeGenFolder',fullfile('$quotedBase','runtime','codegen'),'createDir',true); fprintf('MATLAB paths: cwd=%s; temp=%s; prefs=%s\n',pwd,tempdir,prefdir); $invokeCampaign"
    Write-Host "MATLAB: $MatlabExe"
    Write-Host "Mode: $Action; output: $Base; log: $log"
    # Scope MATLAB startup preferences and temporary files to this child process.
    $oldEnvironment = @{
        TEMP = $env:TEMP; TMP = $env:TMP; TMPDIR = $env:TMPDIR
        MATLAB_PREFDIR = $env:MATLAB_PREFDIR
    }
    try {
        $env:TEMP = Join-Path $Base 'runtime\temp'
        $env:TMP = $env:TEMP
        $env:TMPDIR = $env:TEMP
        $env:MATLAB_PREFDIR = Join-Path $Base 'runtime\matlab_prefs_R2023b'
        $process = Start-Process -FilePath $MatlabExe -ArgumentList @('-batch', ('"' + $commandText + '"')) `
            -WorkingDirectory $Base -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput $log -RedirectStandardError $errlog
    } finally {
        foreach ($name in $oldEnvironment.Keys) {
            [Environment]::SetEnvironmentVariable($name, $oldEnvironment[$name], 'Process')
        }
    }
    if ($process.ExitCode -ne 0) {
        Get-Content -LiteralPath $log -Tail 30 -ErrorAction SilentlyContinue
        Get-Content -LiteralPath $errlog -Tail 30 -ErrorAction SilentlyContinue
        throw "MATLAB exited $($process.ExitCode). Inspect $log and $errlog; rerun the same action to resume."
    }
    Get-Content -LiteralPath $log -Tail 15 -ErrorAction SilentlyContinue
    & (Join-Path $code 'Monitor_HWC.ps1') -Base $Base
} finally {
    if ($held) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
