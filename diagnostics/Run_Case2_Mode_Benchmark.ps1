param(
    [string]$Base = 'D:\HWC',
    [string]$MatlabExe = 'E:\MATLAB2023\bin\matlab.exe',
    [ValidateSet('Both','Accelerator','Rapid')][string]$Mode = 'Both',
    [ValidateRange(5,180)][int]$MaxMinutesPerMode = 30
)
$ErrorActionPreference = 'Stop'
$src = Join-Path $Base 'v2\code'
$baseline = Join-Path $Base 'v2\results\raw\N0001__observation_dt1_a1.mat'
$simRel = 'development\case2\rlc\case2_rlc_simulate.m'
foreach ($file in @($MatlabExe,$baseline,(Join-Path $src $simRel),
    (Join-Path $src 'data\protocol.json'),(Join-Path $src 'data\candidates.json'),
    (Join-Path $src 'models\Case2_RLC_CPL.slx'))) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing prerequisite: $file" }
}
$out = Join-Path $Base ('accelerator_benchmark_'+(Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
New-Item -ItemType Directory -Path $out | Out-Null
$modes = if ($Mode -eq 'Both') { @('Accelerator','Rapid') } else { @($Mode) }
$results = @()
foreach ($name in $modes) {
    $dir = Join-Path $out $name
    New-Item -ItemType Directory -Path $dir | Out-Null
    Copy-Item -LiteralPath $src -Destination (Join-Path $dir 'code') -Recurse
    foreach ($sub in @('runtime\temp','runtime\prefs')) {
        New-Item -ItemType Directory -Path (Join-Path $dir $sub) -Force | Out-Null
    }
    $sim = Join-Path $dir (Join-Path 'code' $simRel)
    $text = [IO.File]::ReadAllText($sim)
    $hook = "set_param(mdl,'FastRestart','on');"
    if ([regex]::Matches($text,[regex]::Escape($hook)).Count -ne 1) {
        throw "Frozen simulation code differs; benchmark aborted: $sim"
    }
    $simulationMode = if ($name -eq 'Rapid') {'rapid-accelerator'} else {'accelerator'}
    $restart = if ($name -eq 'Rapid') {'off'} else {'on'}
    $replacement = "set_param(mdl,'SimulationMode','$simulationMode','FastRestart','$restart');"
    [IO.File]::WriteAllText($sim,$text.Replace($hook,$replacement),[Text.UTF8Encoding]::new($false))
    $baselineForMatlab = $baseline.Replace("'","''")
    $entry = @'
function case2_mode_probe
root=fileparts(mfilename('fullpath')); code=fullfile(root,'code');
addpath(fullfile(code,'campaign'),fullfile(code,'development','case2','rlc'), ...
    fullfile(code,'development','dataset'),root);
assert(strcmp(version('-release'),'2023b'),'MATLAB release must be R2023b.');
c=jsondecode(fileread(fullfile(code,'data','protocol.json')));
pool=jsondecode(fileread(fullfile(code,'data','candidates.json')));
model=fullfile(code,'models','Case2_RLC_CPL.slx');
assert(strcmp(case2_rlc_sha256(model),c.model_sha256),'Frozen model hash mismatch.');
ix=find(strcmp({pool.candidates.id},'N0001'),1);
assert(~isempty(ix),'N0001 is missing.');
b=load('__BASELINE__','record'); baseline=b.record;
assert(strcmp(baseline.state_id,'N0001') && strcmp(baseline.kind,'observation') ...
    && baseline.usable && abs(baseline.Ts-1e-5)<1e-12, ...
    'Frozen baseline observation is invalid.');
assert(isequaln(baseline.parameters,pool.candidates(ix).parameters), ...
    'Baseline parameters do not match N0001.');
guard=case2_rlc_context(code,fullfile(root,'runtime')); %#ok<NASGU>
clock=tic;
candidate=case2_rlc_simulate(model,pool.candidates(ix).parameters, ...
    c.observation,1e-5,'observation',1);
total=toc(clock);
mode='__MODE__';
report=struct('schema','case2_mode_observation_benchmark_v1', ...
    'mode',mode,'status','BLOCKED','baseline_file','__BASELINE__', ...
    'total_seconds',total,'simulation_seconds',candidate.simulation_seconds, ...
    'baseline_simulation_seconds',baseline.simulation_seconds, ...
    'error',candidate.error);
if candidate.usable && isfield(candidate,'time')
    names={'Vbus1','Vbus2','Ifeed1','Ifeed2','Itru','V1','V2', ...
        'I1','I2','Icap1','Icap2','Icmd1','Icmd2','limit1','limit2'};
    assert(isequal(size(candidate.time),size(baseline.time)) && ...
        max(abs(candidate.time(:)-baseline.time(:)))<1e-10, ...
        'Candidate time grid differs from frozen CPU baseline.');
    metrics=struct(); maxRms=0; maxPeak=0;
    for k=1:numel(names)
        name=names{k}; x=candidate.(name); y=baseline.(name);
        x=double(x(:)); y=double(y(:));
        assert(numel(x)==numel(y) && all(isfinite(x)) && all(isfinite(y)), ...
            'Invalid signal: %s',name);
        scale=max(1,sqrt(mean(y.^2)));
        nrms=sqrt(mean((x-y).^2))/scale;
        peak=max(abs(x-y))/max(1,max(abs(y)));
        metrics.(name)=struct('nrms',nrms,'peak',peak);
        maxRms=max(maxRms,nrms);maxPeak=max(maxPeak,peak);
    end
    report.metrics=metrics;report.max_normalized_rms=maxRms;
    report.max_relative_peak=maxPeak;
    report.unchanged_limit_flags=isequal(candidate.limit1,baseline.limit1) && ...
        isequal(candidate.limit2,baseline.limit2);
    report.same_stop_event=strcmp(candidate.stop_event,baseline.stop_event);
    report.same_model_physics=candidate.case2_physics.passed && ...
        baseline.case2_physics.passed;
    report.status='REVIEW_REQUIRED';
    if maxRms<=1e-4 && maxPeak<=1e-3 && report.unchanged_limit_flags && ...
            report.same_stop_event && report.same_model_physics
        report.status='OBSERVATION_MATCH';
    end
    save(fullfile(root,'candidate_observation.mat'),'candidate','-v7');
end
f=fopen(fullfile(root,'benchmark.json'),'w');
assert(f>=0,'Cannot write benchmark.json.');
fprintf(f,'%s\n',jsonencode(report,'PrettyPrint',true));fclose(f);
fprintf('MODE_PROBE %s %s; total=%.3f s; sim=%.3f s\n', ...
    mode,report.status,total,candidate.simulation_seconds);
if ~isempty(candidate.error),fprintf(2,'SIM_ERROR %s\n',candidate.error);end
end
'@
    $entry = $entry.Replace('__BASELINE__',$baselineForMatlab).Replace('__MODE__',$name)
    [IO.File]::WriteAllText((Join-Path $dir 'case2_mode_probe.m'),$entry,[Text.UTF8Encoding]::new($false))
    $keys = @('TEMP','TMP','TMPDIR','MATLAB_PREFDIR')
    $prior = @{}
    foreach ($key in $keys) { $prior[$key] = [Environment]::GetEnvironmentVariable($key,'Process') }
    try {
        $env:TEMP = Join-Path $dir 'runtime\temp'; $env:TMP = $env:TEMP
        $env:TMPDIR = $env:TEMP; $env:MATLAB_PREFDIR = Join-Path $dir 'runtime\prefs'
        Write-Host "Starting $name observation benchmark in $dir"
        $process = Start-Process -FilePath $MatlabExe -ArgumentList @('-batch','"addpath(''..'');case2_mode_probe"') `
            -WorkingDirectory (Join-Path $dir 'code') -PassThru -NoNewWindow `
            -RedirectStandardOutput (Join-Path $dir 'matlab.log') `
            -RedirectStandardError (Join-Path $dir 'matlab.stderr.log')
        $finished = $process.WaitForExit($MaxMinutesPerMode * 60000)
        if (-not $finished) {
            Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
            Write-Host "$name => TIME_LIMIT ($MaxMinutesPerMode min); isolated test stopped"
            $results += [pscustomobject]@{Mode=$name;Status='TIME_LIMIT';Seconds=$null;Log=(Join-Path $dir 'matlab.log')}
            continue
        }
    } finally {
        foreach ($key in $keys) { [Environment]::SetEnvironmentVariable($key,$prior[$key],'Process') }
    }
    $jsonPath = Join-Path $dir 'benchmark.json'
    if (Test-Path -LiteralPath $jsonPath) {
        $data = Get-Content -LiteralPath $jsonPath -Raw | ConvertFrom-Json
        Write-Host "$name => $($data.status); total=$($data.total_seconds) s; simulation=$($data.simulation_seconds) s"
        $results += [pscustomobject]@{Mode=$name;Status=$data.status;Seconds=$data.total_seconds;Log=(Join-Path $dir 'matlab.log')}
    } else {
        Write-Host "$name => COMPILE_OR_RUNTIME_FAILURE; exit $($process.ExitCode); see $(Join-Path $dir 'matlab.log')"
        $results += [pscustomobject]@{Mode=$name;Status='COMPILE_OR_RUNTIME_FAILURE';Seconds=$null;Log=(Join-Path $dir 'matlab.log')}
    }
}
Write-Host "RESULT DIRECTORY: $out"
$results | Format-Table -AutoSize
