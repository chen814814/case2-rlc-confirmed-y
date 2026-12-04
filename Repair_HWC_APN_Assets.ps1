param([string]$Base = 'D:\HWC')
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

# Only repair an untouched campaign. The mutex also guards against a running Pilot/Run.
$mutex = New-Object System.Threading.Mutex($false, 'Global\Case2RLC_HWC_ConfirmedY')
$held = $false
try {
    try { $held = $mutex.WaitOne(0) }
    catch [System.Threading.AbandonedMutexException] { $held = $true }
    if (-not $held) { throw 'A Case2 campaign is running. Stop it before repairing assets.' }

    $code = Join-Path $Base 'code'
    $apn = Join-Path $code 'development\case2\Aircraft_Power_Network'
    $model = Join-Path $code 'models\Case2_RLC_CPL.slx'
    $identity = Join-Path $Base 'results\identity.json'
    if (-not (Test-Path -LiteralPath $model)) { throw "Missing private Case2 model: $model" }
    if (-not (Test-Path -LiteralPath (Join-Path $apn 'Scripts_Data\APN_Model_PARAM.m'))) {
        throw "Missing private APN scripts under $apn"
    }
    $modelHash = (Get-FileHash -LiteralPath $model -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($modelHash -ne 'add124e6d36d097fa76973d5a0e62f3afea9ef509263435f548df5a151e1ae92') {
        throw "Private Case2 model checksum mismatch: $modelHash"
    }
    $results = Join-Path $Base 'results'
    if (Test-Path -LiteralPath $results) {
        $existing = @(Get-ChildItem -LiteralPath $results -Recurse -File | Where-Object {
            $_.FullName -ne $identity
        })
        if ($existing.Count -gt 0) {
            throw "Results already exist ($($existing.Count) files). Stop: do not change assets after simulation."
        }
    }

    $downloadDir = Join-Path $Base 'download'
    New-Item -ItemType Directory -Path $downloadDir -Force | Out-Null
    $archive = Join-Path $downloadDir 'mathworks_apn_R2023b_23.2.3.5.zip'
    if (-not (Test-Path -LiteralPath $archive)) {
        Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/mathworks/Simscape-Aircraft-Power-Network/archive/23.2.3.5.zip' -OutFile $archive
    }
    $archiveHash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($archiveHash -ne '853cbaff746c132d2f0a46b7ef9857214359e38b9542fd569d3644d562f78d12') {
        throw "Official R2023b archive checksum mismatch: $archiveHash"
    }
    # Extract only inputs; the upstream project archive has many unrelated files
    # whose nested paths can exceed legacy Windows PowerShell path limits.
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $stage = Join-Path $downloadDir 'mathworks_apn_R2023b_inputs'
    $source = $stage
    $prefix = 'Simscape-Aircraft-Power-Network-23.2.3.5/'
    $zip = [System.IO.Compression.ZipFile]::OpenRead($archive)
    try {
        $entries = @($zip.Entries | Where-Object {
            $_.FullName.StartsWith($prefix, [System.StringComparison]::Ordinal) -and
            ($_.FullName.EndsWith('.mat', [System.StringComparison]::OrdinalIgnoreCase) -or
             $_.FullName.EndsWith('.ssc', [System.StringComparison]::OrdinalIgnoreCase))
        })
        if ($entries.Count -ne 24) {
            throw "Expected 24 upstream MAT/SSC files; found $($entries.Count)."
        }
        foreach ($entry in $entries) {
            $relative = $entry.FullName.Substring($prefix.Length).Replace('/', '\')
            if ($relative.Contains('..') -or [System.IO.Path]::IsPathRooted($relative)) {
                throw "Unsafe path in upstream archive: $relative"
            }
            $extracted = Join-Path $source $relative
            New-Item -ItemType Directory -Path (Split-Path -Parent $extracted) -Force | Out-Null
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $extracted, $true)
        }
    } finally {
        $zip.Dispose()
    }
    $files = @(Get-ChildItem -LiteralPath $source -Recurse -File | Where-Object {
        $_.Extension -in @('.mat', '.ssc')
    })
    if ($files.Count -ne 24) { throw "Extracted inputs are incomplete: $($files.Count)/24." }
    foreach ($required in @('Scripts_Data\com_bus.mat', 'Scripts_Data\FC_Data\FC01_All_On.mat',
                           'Libraries\Battery\+LeadAcidBattery\C1.ssc')) {
        if (-not (Test-Path -LiteralPath (Join-Path $source $required))) {
            throw "Official R2023b archive is incomplete: $required"
        }
    }

    $pending = @()
    foreach ($file in $files) {
        $relative = $file.FullName.Substring($source.Length + 1)
        $target = Join-Path $apn $relative
        if (Test-Path -LiteralPath $target) {
            $a = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
            $b = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash
            if ($a -ne $b) { throw "Existing APN input differs from official R2023b file: $target" }
        } else {
            $pending += [pscustomobject]@{ Source = $file.FullName; Target = $target }
        }
    }
    foreach ($entry in $pending) {
        New-Item -ItemType Directory -Path (Split-Path -Parent $entry.Target) -Force | Out-Null
        Copy-Item -LiteralPath $entry.Source -Destination $entry.Target
        if ((Get-FileHash -LiteralPath $entry.Source -Algorithm SHA256).Hash -ne
            (Get-FileHash -LiteralPath $entry.Target -Algorithm SHA256).Hash) {
            throw "Copy checksum mismatch: $($entry.Target)"
        }
    }
    if (Test-Path -LiteralPath $identity) {
        $logs = Join-Path $Base 'logs'
        New-Item -ItemType Directory -Path $logs -Force | Out-Null
        $backup = Join-Path $logs ("identity_before_apn_repair_{0}.json" -f (Get-Date -Format 'yyyyMMdd_HHmmss'))
        Move-Item -LiteralPath $identity -Destination $backup
        Write-Host "Archived stale preflight identity: $backup"
    }
    Write-Host "APN repair OK: $($pending.Count) missing MAT/SSC files restored under $apn"
    Write-Host 'Original private Case2 model was preserved. Pilot can be rerun.'
} finally {
    if ($held) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
