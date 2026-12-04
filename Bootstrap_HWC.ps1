param([string]$Base = 'D:\HWC')
$ErrorActionPreference = 'Stop'
$code = Join-Path $Base 'code'
$archive = Join-Path $Base 'HWC_Case2_Required_Assets.zip'
if (-not (Test-Path -LiteralPath $archive)) {
    throw "Copy the private HWC_Case2_Required_Assets.zip to $Base before bootstrapping."
}
$hash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($hash -ne '9e7a83ce8e3e72f9b439c89239040829d65b30273e19e0482a444e312c6c6a85') {
    throw "Assets checksum mismatch: $hash"
}
Expand-Archive -LiteralPath $archive -DestinationPath $code -Force
$model = Join-Path $code 'models\Case2_RLC_CPL.slx'
$modelHash = (Get-FileHash -LiteralPath $model -Algorithm SHA256).Hash.ToLowerInvariant()
if ($modelHash -ne 'add124e6d36d097fa76973d5a0e62f3afea9ef509263435f548df5a151e1ae92') {
    throw 'Case2 model checksum mismatch after extraction.'
}
$repair = Join-Path $code 'Repair_HWC_APN_Assets.ps1'
if (-not (Test-Path -LiteralPath $repair)) { throw 'Missing APN repair script; download the current public repository.' }
& $repair -Base $Base
Write-Host "Verified source model and private assets under $code"
