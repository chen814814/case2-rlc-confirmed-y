[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$base = 'D:\HWC'
$canonical = Join-Path $base 'v2\results\raw'
$outcomes = Join-Path $base 'v2\results\outcomes'
$roots = @('all_candidates', 'parallel_campaign')

function Test-ReparsePoint($item) {
    return [bool]($item.Attributes -band [IO.FileAttributes]::ReparsePoint)
}

function Get-WorkerRawDirectories([string]$path) {
    $start = Get-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue
    if (-not $start -or -not $start.PSIsContainer -or (Test-ReparsePoint $start)) { return }
    $pending = [Collections.Generic.Stack[IO.DirectoryInfo]]::new()
    $pending.Push($start)
    while ($pending.Count -gt 0) {
        $dir = $pending.Pop()
        if ($dir.Name -ieq 'raw' -and $dir.Parent.Name -ieq 'results') {
            $dir
            continue
        }
        if ($dir.Name -in @('code', 'runtime', 'logs', '.git')) { continue }
        foreach ($child in (Get-ChildItem -LiteralPath $dir.FullName -Directory -Force)) {
            if (-not (Test-ReparsePoint $child)) { $pending.Push($child) }
        }
    }
}

function Assert-HwcIdle {
    $workers = Get-CimInstance -ClassName Win32_Process -Filter "Name='MATLAB.exe' OR Name='python.exe' OR Name='pythonw.exe'" |
        Where-Object {
            $_.CommandLine -match '(?i)Run_Case2_All_Candidates\.py|(?:parallel|reverse)_campaign\.py' -or
            ($_.Name -ieq 'MATLAB.exe' -and $_.CommandLine -match '(?i)D:[\\/]HWC(?:[\\/]|[''"])')
        }
    if ($workers) {
        $workers | Select-Object ProcessId, Name | Format-Table -AutoSize | Out-Host
        throw 'HWC workers are still running. Wait for the jobs to stop normally, then rerun this script.'
    }
}

$drive = [IO.DriveInfo]::new('D')
if ($drive.DriveFormat -ne 'NTFS') { throw 'D: must be an NTFS volume for this hard-link cleanup.' }
foreach ($folder in @($base, (Join-Path $base 'v2'), (Join-Path $base 'v2\results'), $canonical, $outcomes)) {
    $item = Get-Item -LiteralPath $folder -Force
    if (-not $item.PSIsContainer -or (Test-ReparsePoint $item)) { throw "Unexpected result directory: $folder" }
}

$published = @{}
foreach ($outcome in (Get-ChildItem -LiteralPath $outcomes -File -Filter '*.json')) {
    if ($outcome.BaseName -match '^[NV]\d{4}$' -and -not (Test-ReparsePoint $outcome)) {
        $meta = Get-Content -LiteralPath $outcome.FullName -Encoding UTF8 -Raw | ConvertFrom-Json
        if ($meta.state_id -eq $outcome.BaseName -and $meta.status -in @('confirmed', 'rejected')) {
            $published[$outcome.BaseName] = $true
        }
    }
}
if ($published.Count -eq 0) { throw 'No published Case2 outcomes were found.' }
$reference = @{}
foreach ($file in (Get-ChildItem -LiteralPath $canonical -File -Filter '*.mat')) {
    if ($file.Length -gt 0 -and -not (Test-ReparsePoint $file) -and
        $file.Name -match '^([NV]\d{4})__' -and $published.ContainsKey($Matches[1])) {
        $reference[$file.Name] = $file
    }
}

$pairs = [Collections.Generic.List[object]]::new()
[long]$sameSizeBytes = 0
foreach ($root in $roots) {
    Write-Host "Checking D:\HWC\$root"
    foreach ($raw in (Get-WorkerRawDirectories (Join-Path $base $root))) {
        foreach ($copy in (Get-ChildItem -LiteralPath $raw.FullName -File -Filter '*.mat')) {
            $original = $reference[$copy.Name]
            if ($original -and $copy.Length -eq $original.Length -and -not (Test-ReparsePoint $copy)) {
                $pairs.Add([pscustomobject]@{ Original = $original.FullName; Copy = $copy.FullName; Bytes = $copy.Length })
                $sameSizeBytes += $copy.Length
            }
        }
    }
}
Write-Host ("Same-name, same-size candidates: {0} files, {1:N2} GiB maximum" -f $pairs.Count, ($sameSizeBytes / 1GB))
if ($pairs.Count -eq 0) { return }

Assert-HwcIdle
Write-Host 'Each pair will be compared by SHA-256. Identical copies will share NTFS storage while retaining both file paths.'
if ((Read-Host 'Type LINK to proceed, or press Enter to exit') -cne 'LINK') { return }
Assert-HwcIdle

Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Microsoft.Win32.SafeHandles;

public static class HwcWorkerCopy
{
    [StructLayout(LayoutKind.Sequential)]
    private struct FileInfo
    {
        public uint Attributes;
        public uint CreationLow, CreationHigh, AccessLow, AccessHigh, WriteLow, WriteHigh;
        public uint Volume, LengthHigh, LengthLow, Links, IndexHigh, IndexLow;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetFileInformationByHandle(SafeFileHandle handle, out FileInfo info);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true, ExactSpelling = true)]
    private static extern bool CreateHardLinkW(string link, string existing, IntPtr reserved);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true, ExactSpelling = true)]
    private static extern bool MoveFileExW(string source, string destination, uint flags);

    private static FileInfo Inspect(FileStream stream)
    {
        FileInfo info;
        if (!GetFileInformationByHandle(stream.SafeFileHandle, out info))
            throw new Win32Exception(Marshal.GetLastWin32Error());
        return info;
    }

    public static bool LinkIfIdentical(string reference, string copy)
    {
        const FileShare sharing = FileShare.Read | FileShare.Delete;
        const int buffer = 1024 * 1024;
        using (var original = new FileStream(reference, FileMode.Open, FileAccess.Read, sharing, buffer, FileOptions.SequentialScan))
        using (var duplicate = new FileStream(copy, FileMode.Open, FileAccess.Read, sharing, buffer, FileOptions.SequentialScan))
        {
            FileInfo a = Inspect(original), b = Inspect(duplicate);
            const uint reparsePoint = 0x400;
            if (a.Volume != b.Volume || (a.Attributes & reparsePoint) != 0 || (b.Attributes & reparsePoint) != 0 ||
                b.Links != 1 || a.Links >= 1023 ||
                (a.IndexHigh == b.IndexHigh && a.IndexLow == b.IndexLow) ||
                original.Length == 0 || original.Length != duplicate.Length)
                return false;

            using (var sha = SHA256.Create())
            {
                string expected = Convert.ToBase64String(sha.ComputeHash(original));
                if (expected != Convert.ToBase64String(sha.ComputeHash(duplicate)))
                    return false;
            }

        }

        // Windows may reject replacement of a destination with an open handle.
        string temporary = Path.Combine(Path.GetDirectoryName(copy), ".hwc-link-" + Guid.NewGuid().ToString("N"));
        if (!CreateHardLinkW(temporary, reference, IntPtr.Zero))
            throw new Win32Exception(Marshal.GetLastWin32Error());
        try
        {
            const uint replaceExisting = 1;
            if (!MoveFileExW(temporary, copy, replaceExisting))
                throw new Win32Exception(Marshal.GetLastWin32Error());
            return true;
        }
        finally
        {
            if (File.Exists(temporary)) File.Delete(temporary);
        }
    }
}
'@

$test = Join-Path $base ('.hwc-link-test-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $test | Out-Null
try {
    $left = Join-Path $test 'original.mat'
    $right = Join-Path $test 'copy.mat'
    [IO.File]::WriteAllBytes($left, [byte[]](2, 4, 6))
    [IO.File]::WriteAllBytes($right, [byte[]](2, 4, 7))
    if ([HwcWorkerCopy]::LinkIfIdentical($left, $right)) { throw 'The different-file self-test failed.' }
    [IO.File]::WriteAllBytes($right, [byte[]](2, 4, 6))
    if (-not [HwcWorkerCopy]::LinkIfIdentical($left, $right) -or
        [HwcWorkerCopy]::LinkIfIdentical($left, $right) -or
        (Get-FileHash -LiteralPath $left).Hash -ne (Get-FileHash -LiteralPath $right).Hash) {
        throw 'The identical-file self-test failed.'
    }
} finally {
    Remove-Item -LiteralPath $test -Recurse -Force
}
Write-Host 'NTFS self-test passed. Checking MAT files...'

$before = $drive.AvailableFreeSpace
[long]$linkedBytes = 0
$linked = 0
$errors = 0
for ($n = 0; $n -lt $pairs.Count; $n++) {
    if ($n % 100 -eq 0) { Assert-HwcIdle }
    $pair = $pairs[$n]
    try {
        if ([HwcWorkerCopy]::LinkIfIdentical($pair.Original, $pair.Copy)) {
            $linked++
            $linkedBytes += $pair.Bytes
        }
    } catch {
        $errors++
        if ($errors -le 5) { Write-Warning "$($pair.Copy): $($_.Exception.Message)" }
        if ($errors -ge 5 -and $linked -eq 0) { throw 'No links succeeded. Stopped after five file errors.' }
    }
    if (($n + 1) % 25 -eq 0 -or ($n + 1) -eq $pairs.Count) {
        Write-Host ("Checked {0}/{1}; linked {2}; D free {3:N2} GiB" -f ($n + 1), $pairs.Count, $linked, ($drive.AvailableFreeSpace / 1GB))
    }
}
$after = $drive.AvailableFreeSpace
Write-Host ("DONE: linked {0} files ({1:N2} GiB logical); D free {2:N2} GiB; free space change {3:N2} GiB; errors {4}" -f $linked, ($linkedBytes / 1GB), ($after / 1GB), (($after - $before) / 1GB), $errors)
