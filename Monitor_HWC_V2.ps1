param([string]$Base = 'D:\HWC\v2')
$ErrorActionPreference = 'Stop'
$progress = Join-Path $Base 'results\progress.json'
if (-not (Test-Path -LiteralPath $progress)) { Write-Host 'V2 Pilot has not started.'; return }
$p = Get-Content -LiteralPath $progress -Raw -Encoding UTF8 | ConvertFrom-Json
$outcomes = @(Get-ChildItem -LiteralPath (Join-Path $Base 'results\outcomes') -Filter '*.json' -File -ErrorAction SilentlyContinue)
$confirmed = @($outcomes | ForEach-Object {
    Get-Content -LiteralPath $_.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
} | Where-Object { $_.status -eq 'confirmed' })
$excludedPath = Join-Path $Base 'results\feature_excluded.json'
$excluded = @()
if (Test-Path -LiteralPath $excludedPath) {
    $excluded = @((Get-Content -LiteralPath $excludedPath -Raw -Encoding UTF8 | ConvertFrom-Json).state_ids)
}
$trainable = @($confirmed | Where-Object { $_.state_id -notin $excluded })
$raw = @(Get-ChildItem -LiteralPath (Join-Path $Base 'results\raw') -Filter '*.mat' -File -ErrorAction SilentlyContinue)
Write-Host ("Updated: {0}; stage: {1}; state: {2}" -f $p.updated_local,$p.status,$p.candidate)
Write-Host ("Confirmed Y labels: {0} new; possible trainable new after last graph audit: {1}/{2}" -f `
    $confirmed.Count,$trainable.Count,$p.new_goal)
Write-Host ("Original 24 plus last-audited new: {0}/{1}" -f `
    (24+$trainable.Count),(24+$p.new_goal))
Write-Host ("Terminal states {0}/{1}; MAT records {2}" -f $outcomes.Count,$p.candidate_pool,$raw.Count)
Write-Host 'Graph assembly and split checks are still required before READY_FOR_TRAINING.'
$acceptance = Join-Path $Base 'results\assembly_status.json'
if (Test-Path -LiteralPath $acceptance) {
    $a = Get-Content -LiteralPath $acceptance -Raw -Encoding UTF8 | ConvertFrom-Json
    Write-Host ("Last graph assembly status: {0}" -f $a.status)
}
