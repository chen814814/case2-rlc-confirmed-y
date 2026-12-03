param(
    [ValidateSet('Pilot','Run','Status')][string]$Action = 'Pilot',
    [string]$Base = 'D:\HWC',
    [string]$MatlabExe = ''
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
    New-Item -ItemType Directory -Force -Path (Join-Path $Base 'logs') | Out-Null
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $log = Join-Path $Base ("logs\hwc_{0}_{1}.log" -f $Action.ToLowerInvariant(), $stamp)
    $errlog = Join-Path $Base ("logs\hwc_{0}_{1}.stderr.log" -f $Action.ToLowerInvariant(), $stamp)
    $limit = 'Inf'
    if ($Action -eq 'Pilot') { $limit = '1' }
    $quotedBase = $Base.Replace("'", "''")
    $quotedCode = (Join-Path $code 'campaign').Replace("'", "''")
    $commandText = "addpath('$quotedCode'); hwc_run('$quotedBase',$limit);"
    Write-Host "MATLAB: $MatlabExe"
    Write-Host "Mode: $Action; output: $Base; log: $log"
    $process = Start-Process -FilePath $MatlabExe -ArgumentList @('-batch', ('"' + $commandText + '"')) `
        -NoNewWindow -Wait -PassThru -RedirectStandardOutput $log -RedirectStandardError $errlog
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
