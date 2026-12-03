param([string]$Base = 'D:\HWC')
$ErrorActionPreference = 'Stop'
$progress = Join-Path $Base 'results\progress.json'
if (-not (Test-Path -LiteralPath $progress)) {
    Write-Host "No campaign progress at $progress. Run Pilot first."
    return
}
$p = Get-Content -LiteralPath $progress -Raw -Encoding UTF8 | ConvertFrom-Json
$outcomes = Join-Path $Base 'results\outcomes'
$done = @(Get-ChildItem -LiteralPath $outcomes -Filter 'N*.json' -File -ErrorAction SilentlyContinue)
$ok = @($done | ForEach-Object { Get-Content -LiteralPath $_.FullName -Raw -Encoding UTF8 | ConvertFrom-Json } | Where-Object { $_.status -eq 'confirmed' })
$raw = @(Get-ChildItem -LiteralPath (Join-Path $Base 'results\raw') -Filter '*.mat' -File -ErrorAction SilentlyContinue)
Write-Host ("Updated: {0}" -f $p.updated_local)
Write-Host ("Stage: {0}; candidate: {1}" -f $p.status, $p.candidate)
Write-Host ("NEW confirmed Y: {0}/176; with original 24: {1}/200" -f $ok.Count, (24 + $ok.Count))
Write-Host ("Candidates terminal: {0}/{1}; MAT files saved: {2}" -f $done.Count, $p.candidate_pool, $raw.Count)
if ($p.status -eq 'CANDIDATE_POOL_EXHAUSTED') {
    Write-Host 'The finite candidate pool ended before 200. Review rejection reasons in results\outcomes.'
}
Write-Host ("Labels: {0}" -f (Join-Path $Base 'results\confirmed_combined.csv'))
