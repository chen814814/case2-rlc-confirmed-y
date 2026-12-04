$ErrorActionPreference = 'Stop'
$cpu = @(Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors)
$memory = Get-CimInstance Win32_OperatingSystem
$running = @(Get-CimInstance Win32_Process -Filter "name = 'MATLAB.exe'" |
    Select-Object ProcessId, ParentProcessId, @{Name='MemoryGB';Expression={[math]::Round($_.WorkingSetSize / 1GB, 2)}})
[pscustomobject]@{
    CPU = $cpu
    TotalMemoryGB = [math]::Round($memory.TotalVisibleMemorySize / 1MB, 2)
    FreeMemoryGB = [math]::Round($memory.FreePhysicalMemory / 1MB, 2)
    MatlabProcesses = $running
    SuggestedFirstWorkers = 2
} | ConvertTo-Json -Depth 5
