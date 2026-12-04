param([string]$Base='D:\HWC',[string]$MatlabExe='E:\MATLAB2023\bin\matlab.exe')
$ErrorActionPreference='Stop'
$src=Join-Path $Base 'v2\code'
foreach($p in @($MatlabExe,"$src\models\Case2_RLC_CPL.slx","$src\development\case2\rlc\case2_rlc_simulate.m","$src\data\protocol.json","$src\data\candidates.json")){
    if(-not(Test-Path -LiteralPath $p -PathType Leaf)){throw "Missing: $p"}
}
$out=Join-Path $Base ('gpu_replay_'+(Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
New-Item -ItemType Directory -Path $out | Out-Null
Copy-Item -LiteralPath $src -Destination "$out\code" -Recurse
New-Item -ItemType Directory -Path "$out\runtime\temp","$out\runtime\prefs" -Force | Out-Null
$sim="$out\code\development\case2\rlc\case2_rlc_simulate.m"
$original=[IO.File]::ReadAllText($sim)
$hook1="set_param(mdl,'FastRestart','on');"
$hook2='clock=tic; so=sim(in); record.simulation_seconds=toc(clock);'
foreach($h in @($hook1,$hook2)){
    if([regex]::Matches($original,[regex]::Escape($h)).Count -ne 1){throw "Frozen runner differs at: $h"}
}
$captureSetup=@'
set_param(mdl,'SaveFormat','Dataset','SaveState','on', ...
    'StateSaveName','replay_xout','SignalLogging','on', ...
    'SignalLoggingName','replay_logsout', ...
    'LimitDataPoints','off','Decimation','1');
% The production runner passes these through SimulationInput at sim time.
% update compiles early; supply its temporary placeholders in this process.
for replayBranch=1:2
    assignin('base',sprintf('rlc_pref%d',replayBranch), ...
        timeseries(zeros(2,1),[0;pr.Tstop]));
end
set_param(mdl,'SimulationCommand','update');
case2_replay_ports(mdl);
case2_replay_sps_ports(mdl,Ts);
'@
$patched=$original.Replace($hook1,($captureSetup+[Environment]::NewLine+$hook1))
$captureHook=@'
clock=tic; so=sim(in); record.simulation_seconds=toc(clock);
case2_replay_save(so,record,mdl,Ts);
record.status='diagnostic_capture_only'; return;
'@
$patched=$patched.Replace($hook2,$captureHook)
[IO.File]::WriteAllText($sim,$patched,[Text.UTF8Encoding]::new($false))

@'
function case2_replay_main
root=fileparts(mfilename('fullpath')); code=fullfile(root,'code');
addpath(fullfile(code,'campaign'),fullfile(code,'development','case2','rlc'), ...
    fullfile(code,'development','dataset'),root);
assert(strcmp(version('-release'),'2023b'),'Expected MATLAB R2023b.');
model=fullfile(code,'models','Case2_RLC_CPL.slx');
c=jsondecode(fileread(fullfile(code,'data','protocol.json')));
pool=jsondecode(fileread(fullfile(code,'data','candidates.json')));
assert(strcmp(case2_rlc_sha256(model),c.model_sha256),'Frozen model SHA-256 mismatch.');
assert(isequal(c.observation.Ts(:),[1e-5;5e-6]),'Unexpected step sizes.');
ix=find(strcmp({pool.candidates.id},'N0001'),1);
assert(~isempty(ix),'Missing N0001.');
ctx=case2_rlc_context(code,fullfile(root,'runtime')); %#ok<NASGU>
pr=c.observation; pr.supply=c.supply; pr.Tstop=0.0125;
for Ts=[1e-5 5e-6]
    rec=case2_rlc_simulate(model,pool.candidates(ix).parameters,pr,Ts,'supply',1);
    assert(strcmp(rec.status,'diagnostic_capture_only'),'Capture %.0f us failed: %s',Ts*1e6,rec.error);
    if bdIsLoaded('Case2_RLC_CPL')
        set_param('Case2_RLC_CPL','FastRestart','off');
        close_system('Case2_RLC_CPL',0);
    end
end
fprintf('CAPTURE_COMPLETE: %s\n',root);
end
'@ | Set-Content -LiteralPath "$out\case2_replay_main.m" -Encoding ASCII

@'
function case2_replay_ports(mdl)
det=[mdl '/TRU DC Loads/Detailed']; n=0; seen=[];
for branch=1:2
    prefix=[det '/CPL' num2str(branch) '_'];
    for suffix={'VM','CM','Vneg','I_cmd','limit_active','CCS'}
        b=getSimulinkBlockHandle([prefix suffix{1}]);
        if b==-1, continue; end
        p=get_param(b,'PortHandles');
        if strcmp(suffix{1},'CCS')
            if isempty(p.Inport), continue; end
            li=get_param(p.Inport(1),'Line');
            if li==-1, continue; end
            h=get_param(li,'SrcPortHandle');
        else
            h=p.Outport;
        end
        for q=h(:)'
            if q<=0 || any(seen==q), continue; end
            try
                if get_param(q,'Line')==-1, continue; end
                label=sprintf('replay_%s_%d_%d',suffix{1},branch,n+1);
                set_param(q,'DataLogging','on','DataLoggingNameMode','Custom','DataLoggingName',label);
                n=n+1; seen(end+1)=q; %#ok<AGROW>
                fprintf('Enabled %s on %s\n',label,get_param(q,'Parent'));
            catch err
                fprintf('Port not loggable: %s\n',err.message);
            end
        end
    end
end
end
'@ | Set-Content -LiteralPath "$out\case2_replay_ports.m" -Encoding ASCII

@'
function case2_replay_sps_ports(mdl,Ts)
% Locate the generated SPS equivalent after model update, before Fast Restart.
b=[mdl '/powergui/EquivalentModel1/State-Space'];
bh=getSimulinkBlockHandle(b);
assert(bh~=-1,'replay:SPSBlock', ...
    'SPS State-Space block absent after update. No 78-input replay is possible.');
p=get_param(bh,'PortHandles');
assert(~isempty(p.Inport),'replay:SPSInput','SPS equivalent has no input ports.');
port_map=struct('port',{},'source_block',{},'source_port',{},'signal_name',{});
for j=1:numel(p.Inport)
    line=get_param(p.Inport(j),'Line');
    assert(line~=-1,'replay:SPSInput','Unconnected SPS input port %d.',j);
    source=get_param(line,'SrcPortHandle');
    assert(source>0,'replay:SPSInput','Missing source for SPS input port %d.',j);
    label=sprintf('replay_sps_u_%d',j);
    try
        set_param(source,'DataLogging','on','DataLoggingNameMode','Custom', ...
            'DataLoggingName',label,'DataLoggingLimitDataPoints','off', ...
            'DataLoggingDecimateData','off');
    catch err
        error('replay:SPSInputLogging','Cannot log SPS input port %d: %s',j,err.message);
    end
    % A generated SPS subsystem may omit its signal from logsout. Tap the
    % identical existing output line in this disposable model copy.
    parent=get_param(get_param(source,'Parent'),'Parent');
    sink=[parent '/ReplaySPSInput' num2str(j)];
    add_block('simulink/Sinks/To Workspace',sink, ...
        'VariableName',label,'SaveFormat','Timeseries', ...
        'MaxDataPoints','inf','Decimation','1');
    ports=get_param(sink,'PortHandles');
    add_line(parent,source,ports.Inport(1),'autorouting','on');
    port_map(end+1)=struct('port',j,'source_block',get_param(source,'Parent'), ...
        'source_port',get_param(source,'PortNumber'),'signal_name',label); %#ok<AGROW>
    fprintf('SPS input %d: %s, source %s\n',j,label,get_param(source,'Parent'));
end
sps=power_analyze(mdl,'structure');
assert(size(sps.A,1)==33 && size(sps.B,2)==78 && size(sps.C,1)==132 && ...
    size(sps.inputs,1)==78,'replay:SPSMapping', ...
    'SPS matrix/input ordering does not match the expected 33/78/132 structure.');
root=fileparts(which('case2_replay_main'));
tag=sprintf('dt%d',round(Ts*1e6));
save(fullfile(root,['sps_structure_' tag '.mat']),'sps','port_map','-v7');
end
'@ | Set-Content -LiteralPath "$out\case2_replay_sps_ports.m" -Encoding ASCII

@'
function case2_replay_save(so,rec,mdl,Ts)
root=fileparts(mfilename('fullpath'));
tag=sprintf('dt%d',round(Ts*1e6));
states=unpack(so,'replay_xout'); signals=unpack(so,'replay_logsout');
% Prefer a direct To Workspace tap if the generated SPS line was not
% included in logsout. Both tap paths read the same source port.
for k=1:2
    label=sprintf('replay_sps_u_%d',k);
    if any(strcmp({signals.name},label)), continue; end
    try
        value=series(so.get(label));
        if ~isempty(value.time)
            signals(end+1)=struct('name',label,'path', ...
                [mdl '/powergui/EquivalentModel1'],'port',k, ...
                'time',value.time,'data',value.data); %#ok<AGROW>
            fprintf('To Workspace captured SPS input port %d, %d samples\n', ...
                k,numel(value.time));
        end
    catch err
        fprintf('SPS input port %d tap missing: %s\n',k,err.message);
    end
end
idx=contains({states.path},[mdl '/powergui/EquivalentModel1/State-Space']);
assert(nnz(idx)==1,'replay:SPSState','Missing or ambiguous SPS state vector.');
sps_state=states(idx);
assert(size(sps_state.data,2)==33 && sps_state.time(1)<=Ts+1e-10 && ...
    sps_state.time(end)>=.0125-Ts-1e-10, ...
    'replay:SPSState','33 SPS states are not recorded over the complete 12.5 ms.');
names_u={signals.name};
sel=find(startsWith(names_u,'replay_sps_u_'));
assert(~isempty(sel),'replay:SPSInput','SPS input logging returned no signals.');
input_ports=zeros(1,numel(sel)); width=0;
for j=1:numel(sel)
    row=signals(sel(j));
    parsed=sscanf(row.name,'replay_sps_u_%d');
    assert(numel(parsed)==1 && parsed>=1 && ...
        size(row.data,1)==numel(row.time) && row.time(1)<=Ts+1e-10 && ...
        row.time(end)>=.0125-Ts-1e-10,'replay:SPSInput', ...
        'Incomplete SPS input port recording: %s.',row.name);
    input_ports(j)=parsed; width=width+size(row.data,2);
end
assert(numel(unique(input_ports))==numel(sel) && ...
    isequal(sort(input_ports),1:numel(sel)) && width==78, ...
    'replay:SPSInput','Captured SPS input width %d across %d ports, expected 78.',width,numel(sel));
measurements=struct();
names={'dataset_Vbus1','dataset_Vbus2','dataset_Ifeed1','dataset_Ifeed2', ...
    'dataset_Itru','cpl1_V_cpl','cpl2_V_cpl','cpl1_I_cpl','cpl2_I_cpl', ...
    'rlc_Icap1','rlc_Icap2','cpl1_I_cmd','cpl2_I_cmd','cpl1_limit_active','cpl2_limit_active'};
for i=1:numel(names)
    try
        m=series(so.get(names{i}));
        if ~isempty(m.time), measurements.(names{i})=m; end
    catch err
        fprintf('Measurement unavailable: %s: %s\n',names{i},err.message);
    end
end
known=struct('Ts',Ts,'state_id','N0001','lambda',1,'short_capture',true, ...
    'sps_input_width',width,'sps_input_ports',numel(sel), ...
    'stop_event',char(so.SimulationMetadata.ExecutionInfo.StopEvent), ...
    'wall_seconds',rec.simulation_seconds);
inv={};
try
    for bt={'DiscreteStateSpace','S-Function'}
        v=find_system(mdl,'LookUnderMasks','all','FollowLinks','off', ...
            'MatchFilter',@Simulink.match.allVariants,'BlockType',bt{1});
        inv=[inv;v(:)]; %#ok<AGROW>
    end
catch err
    fprintf('Block inventory incomplete: %s\n',err.message);
end
save(fullfile(root,['capture_' tag '.mat']),'states','signals','measurements','known','inv','-v7');
last=NaN; if isfield(measurements,'dataset_Vbus1'), last=measurements.dataset_Vbus1.time(end); end
summary=struct('known',known,'last_bus_time',last,'state_count',numel(states), ...
    'sps_state_samples',numel(sps_state.time), ...
    'signal_count',numel(signals),'measurements',{fieldnames(measurements)}, ...
    'state_paths',{{states.path}},'signal_names',{{signals.name}},'candidate_blocks',{inv});
f=fopen(fullfile(root,['summary_' tag '.json']),'w');
assert(f>=0,'Could not write summary.');
fprintf(f,'%s\n',jsonencode(summary,'PrettyPrint',true)); fclose(f);
fprintf('SAVED %s: states=%d, signals=%d, last_bus_time=%.9g\n',tag,numel(states),numel(signals),last);
end

function rows=unpack(so,name)
rows=struct('name',{},'path',{},'port',{},'time',{},'data',{});
try ds=so.get(name); catch err, fprintf('%s unavailable: %s\n',name,err.message); return; end
if ~isa(ds,'Simulink.SimulationData.Dataset'), return; end
for i=1:numElements(ds)
    try
        el=getElement(ds,i); m=series(el.Values);
        if isempty(m.time), continue; end
        path=''; port=[];
        try path=char(el.BlockPath.getBlock(1)); catch, end
        try port=el.PortIndex; catch, end
        rows(end+1)=struct('name',el.Name,'path',path,'port',port,'time',m.time,'data',m.data); %#ok<AGROW>
    catch err
        fprintf('%s element %d not exported: %s\n',name,i,err.message);
    end
end
end

function m=series(a)
m=struct('time',[],'data',[]);
if isa(a,'timeseries') && (isnumeric(a.Data) || islogical(a.Data))
    m.time=a.Time(:); m.data=a.Data;
elseif istimetable(a) && width(a)==1 && isduration(a.Properties.RowTimes)
    x=a{:,1};
    if isnumeric(x) || islogical(x), m.time=seconds(a.Properties.RowTimes); m.data=x; end
end
end
'@ | Set-Content -LiteralPath "$out\case2_replay_save.m" -Encoding ASCII

$names=@('TEMP','TMP','TMPDIR','MATLAB_PREFDIR')
$prior=@{}
foreach($key in $names){$prior[$key]=[Environment]::GetEnvironmentVariable($key,'Process')}
try{
    $env:TEMP="$out\runtime\temp"
    $env:TMP=$env:TEMP
    $env:TMPDIR=$env:TEMP
    $env:MATLAB_PREFDIR="$out\runtime\prefs"
    Write-Host "Replay output: $out"
    # MATLAB's default CacheFolder follows its initial working directory.
    # Start from the cloned code directory, a sibling of runtime\temp.
    $argsList=@('-batch','"addpath(''..'');case2_replay_main"')
    $proc=Start-Process -FilePath $MatlabExe -ArgumentList $argsList -WorkingDirectory "$out\code" -NoNewWindow -Wait -PassThru -RedirectStandardOutput "$out\replay.log" -RedirectStandardError "$out\replay.stderr.log"
}finally{
    foreach($key in $names){[Environment]::SetEnvironmentVariable($key,$prior[$key],'Process')}
}
Get-Content -LiteralPath "$out\replay.log" -Tail 18
if($proc.ExitCode -ne 0){
    Get-Content -LiteralPath "$out\replay.stderr.log" -Tail 35
    throw "Replay incomplete (MATLAB exit $($proc.ExitCode)). See logs in $out"
}
Get-ChildItem -LiteralPath $out -File | Where-Object Name -Match '^(capture_|summary_)' | Select-Object Name,Length
