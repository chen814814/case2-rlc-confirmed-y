param([string]$Base = 'D:\HWC')
$ErrorActionPreference = 'Stop'
$code = Join-Path $Base 'code'
$archive = Join-Path $Base 'HWC_Case2_Required_Assets.zip'
if (-not (Test-Path -LiteralPath $archive)) {
    throw "Copy the private HWC_Case2_Required_Assets.zip to $Base before bootstrapping."
}
$hash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
if ($hash -ne 'b964f6b3d9065a803661acc27437fe9aa4b2adf69138b14b5c5beb7467a135a4') {
    throw "Assets checksum mismatch: $hash"
}
Expand-Archive -LiteralPath $archive -DestinationPath $code -Force
$model = Join-Path $code 'models\Case2_RLC_CPL.slx'
$modelHash = (Get-FileHash -LiteralPath $model -Algorithm SHA256).Hash.ToLowerInvariant()
if ($modelHash -ne 'add124e6d36d097fa76973d5a0e62f3afea9ef509263435f548df5a151e1ae92') {
    throw 'Case2 model checksum mismatch after extraction.'
}
Write-Host "Verified source model and private assets under $code"
