param(
    [string]$Base = 'D:\HWC',
    [string]$PublicSource = '',
    [string]$PythonExe = ''
)
$ErrorActionPreference = 'Stop'
if (-not $PublicSource) { $PublicSource = Split-Path -Parent $MyInvocation.MyCommand.Path }
$original = Join-Path $Base 'code'
$v2 = Join-Path $Base 'v2'
$target = Join-Path $v2 'code'
$identity = Join-Path $v2 'results\identity.json'
$pilot = Join-Path $Base 'results\outcomes\N0001.json'
if (-not $PythonExe) {
    $localPython = Join-Path $Base 'python_venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $localPython) { $PythonExe = $localPython }
    else {
        $found = Get-Command python.exe -ErrorAction SilentlyContinue
        if ($found) { $PythonExe = $found.Source }
    }
}
if (-not $PythonExe -or -not (Test-Path -LiteralPath $PythonExe)) {
    throw 'Python 3.11+ is required to create the finite public factor plan.'
}

foreach ($required in @(
    (Join-Path $original 'Run_HWC.ps1'),
    (Join-Path $original 'data\protocol.json'),
    (Join-Path $original 'data\candidates.json'),
    (Join-Path $original 'data\old_confirmed_24.json'),
    (Join-Path $PublicSource 'campaign_v2\hwc_run.m'),
    (Join-Path $PublicSource 'campaign_v2\case2_rlc_simulate.m'),
    (Join-Path $PublicSource 'planning\generate_plan_v2.py'),
    (Join-Path $PublicSource 'assemble_v2\assemble.py'),
    (Join-Path $PublicSource 'assemble_v2\ranking.py'),
    (Join-Path $PublicSource 'assemble_v2\qualify.py'),
    (Join-Path $PublicSource 'assemble_v2\rlc_features.py'),
    (Join-Path $PublicSource 'assemble_v2\requirements.txt'),
    (Join-Path $PublicSource 'Monitor_HWC_V2.ps1'),
    $pilot
)) { if (-not (Test-Path -LiteralPath $required)) { throw "Missing prerequisite: $required" } }

$oldPilot = Get-Content -LiteralPath $pilot -Raw -Encoding UTF8 | ConvertFrom-Json
if ($oldPilot.status -ne 'confirmed') { throw 'Original N0001 is not a confirmed Y.' }
if (Test-Path -LiteralPath $identity) {
    Write-Host "Frozen v2 identity exists. Preserving $target and all results."
    return
}
if (Test-Path -LiteralPath $target) {
    throw "Incomplete v2 preparation at $target. Inspect before retrying; no files overwritten."
}

New-Item -ItemType Directory -Force -Path $v2 | Out-Null
Copy-Item -LiteralPath $original -Destination $target -Recurse

try {
    $planPath = Join-Path $v2 'factor_plan.json'
    & $PythonExe (Join-Path $PublicSource 'planning\generate_plan_v2.py') --output $planPath
    if ($LASTEXITCODE -ne 0) { throw 'Could not generate the v2 physical design.' }
    $plan = Get-Content -LiteralPath $planPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($plan.schema -ne 'hwc_public_factor_design_v2' -or @($plan.candidates).Count -ne 1179) {
        throw 'Public factor plan failed its shape check.'
    }
    $protocolPath = Join-Path $target 'data\protocol.json'
    $protocol = Get-Content -LiteralPath $protocolPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($protocol.schema -ne 'hwc_confirmed_y_protocol_v1' -or $protocol.goal_new -ne 176) {
        throw 'Original physical protocol is unexpected; stop instead of converting it.'
    }
    $oldCandidates = Get-Content -LiteralPath (Join-Path $original 'data\candidates.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $reference = $oldCandidates.candidates[0]
    if ($reference.id -ne 'N0001') { throw 'N0001 reference state is missing.' }
    $reference | Add-Member -NotePropertyName cohort -NotePropertyValue 'train' -Force
    foreach ($name in @('Rf1','Lf1','Cf1','Rf2','Lf2','Cf2')) {
        if (-not $protocol.nominal.PSObject.Properties[$name]) { throw "Missing nominal component $name" }
    }

    $candidates = New-Object System.Collections.ArrayList
    [void]$candidates.Add($reference)
    foreach ($row in $plan.candidates) {
        $parameters = [ordered]@{}
        foreach ($field in $protocol.nominal.PSObject.Properties) {
            $parameters[$field.Name] = [double]$field.Value
        }
        foreach ($field in $row.factors.PSObject.Properties) {
            $parameters[$field.Name] = [double]$parameters[$field.Name] * [double]$field.Value
        }
        [void]$candidates.Add([ordered]@{id = $row.id; parameters = $parameters; `
            factors = $row.factors; cohort = $row.cohort})
    }
    $protocol.schema = 'hwc_confirmed_y_protocol_v2'
    $protocol.goal_new = 276
    $utf8 = [System.Text.UTF8Encoding]::new($false)
    [System.IO.File]::WriteAllText($protocolPath, ($protocol | ConvertTo-Json -Depth 32), $utf8)
    $pool = [ordered]@{schema = 'hwc_candidate_pool_v2'; candidates = $candidates.ToArray()}
    [System.IO.File]::WriteAllText((Join-Path $target 'data\candidates.json'), `
        ($pool | ConvertTo-Json -Depth 32), $utf8)

    Copy-Item -LiteralPath (Join-Path $PublicSource 'campaign_v2\hwc_run.m') `
        -Destination (Join-Path $target 'campaign\hwc_run.m') -Force
    Copy-Item -LiteralPath (Join-Path $PublicSource 'campaign_v2\case2_rlc_simulate.m') `
        -Destination (Join-Path $target 'development\case2\rlc\case2_rlc_simulate.m') -Force
    Copy-Item -LiteralPath (Join-Path $PublicSource 'Monitor_HWC_V2.ps1') `
        -Destination (Join-Path $target 'Monitor_HWC.ps1') -Force
    New-Item -ItemType Directory -Force -Path (Join-Path $target 'assemble_v2') | Out-Null
    Copy-Item -LiteralPath (Join-Path $PublicSource 'assemble_v2\assemble.py') `
        -Destination (Join-Path $target 'assemble_v2\assemble.py') -Force
    Copy-Item -LiteralPath (Join-Path $PublicSource 'assemble_v2\ranking.py') `
        -Destination (Join-Path $target 'assemble_v2\ranking.py') -Force
    Copy-Item -LiteralPath (Join-Path $PublicSource 'assemble_v2\qualify.py') `
        -Destination (Join-Path $target 'assemble_v2\qualify.py') -Force
    Copy-Item -LiteralPath (Join-Path $PublicSource 'assemble_v2\rlc_features.py') `
        -Destination (Join-Path $target 'assemble_v2\rlc_features.py') -Force
    Copy-Item -LiteralPath (Join-Path $PublicSource 'assemble_v2\requirements.txt') `
        -Destination (Join-Path $target 'assemble_v2\requirements.txt') -Force
    New-Item -ItemType Directory -Force -Path (Join-Path $target 'planning') | Out-Null
    Copy-Item -LiteralPath (Join-Path $PublicSource 'planning\generate_plan_v2.py') `
        -Destination (Join-Path $target 'planning\generate_plan_v2.py') -Force
    Write-Host "Prepared 1180 states in $target. Original $original and $Base\results were not modified."
} catch {
    # The v2 identity has not been frozen, so only the incomplete copy is removed.
    if (-not (Test-Path -LiteralPath $identity)) { Remove-Item -LiteralPath $target -Recurse -Force -ErrorAction SilentlyContinue }
    throw
}
