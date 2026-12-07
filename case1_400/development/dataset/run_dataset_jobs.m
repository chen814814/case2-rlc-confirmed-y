function report = run_dataset_jobs(manifestFile, varargin)
%RUN_DATASET_JOBS Serial by default; opt-in two independent process workers.
% Workers=1/2, MaxJobs=Inf, Resume=true, Family='', WallTimeSeconds=Inf.
% WallTimeSeconds stops dispatch, then finishes in-flight jobs (soft budget).
% ReportEvery controls aggregate checkpoints. Each raw job is always saved immediately.
    opts=struct('MaxJobs',inf,'Resume',true,'Case','case1','Family','','BaselineOnly',false,'Workers',1, ...
        'WallTimeSeconds',inf,'ReportEvery',1);
    assert(mod(numel(varargin),2)==0,'Options must be name/value pairs.');
    for k=1:2:numel(varargin)
        name=char(varargin{k});
        assert(isfield(opts,name),'Unknown option: %s',name);
        opts.(name)=varargin{k+1};
    end
    validateattributes(opts.Workers,{'numeric'},{'scalar','integer','>=',1,'<=',2});
    validateattributes(opts.ReportEvery,{'numeric'},{'scalar','integer','positive','finite'});
    assert(islogical(opts.Resume) && isscalar(opts.Resume),'Resume must be logical true/false.');
    assert(isscalar(opts.MaxJobs) && opts.MaxJobs>=0 && ...
        (isinf(opts.MaxJobs) || opts.MaxJobs==floor(opts.MaxJobs)),'Invalid MaxJobs.');
    assert(isscalar(opts.WallTimeSeconds) && opts.WallTimeSeconds>=0,'Invalid WallTimeSeconds.');
    opts.Case=validatestring(opts.Case,{'case1'});
    [found,info]=fileattrib(char(manifestFile));
    assert(found,'Manifest not found: %s',char(manifestFile));
    manifestFile=info.Name; manifest=jsondecode(fileread(manifestFile));
    out=fileparts(manifestFile);
    root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
    assert(exist('sim','builtin')==5 || exist('sim','file')~=0,'Simulink is unavailable.');
    models={'Case1_Single_CPL_Instability'};
    for k=1:numel(models)
        assert(~bdIsLoaded(models{k}),'Close %s before starting dataset jobs.',models{k});
    end
    if ~isfolder(fullfile(out,'raw')), mkdir(fullfile(out,'raw')); end
    lockPath=fullfile(out,'.dataset_executor_lock');
    assert(java.io.File(lockPath).mkdir(), ...
        'dataset:OutputLocked','Output is locked: %s. If stale, verify no worker is running before removing it.',lockPath);
    cleanupState=containers.Map('KeyType','char','ValueType','any');
    cleanupState('futures')=[]; cleanupState('contexts')=[]; cleanupState('client')=[];
    cleanupState('lock')=lockPath; cleanupState('done')=false;
    cleanupGuard=onCleanup(@() cleanup_all(cleanupState)); %#ok<NASGU>
    batchClock=tic;
    report=struct('completed',0,'failed',0,'skipped',0,'attempted',0, ...
        'workers',opts.Workers,'manifest_id',manifest.manifest_id,'wall_seconds',0, ...
        'pool_start_seconds',0,'remaining_eligible',0,'stop_reason','completed', ...
        'jobs',struct('job_id',{},'status',{},'total_seconds',{},'sim_call_seconds',{}, ...
                      'save_seconds',{},'worker_setup_seconds',{}));
    jobs=manifest.jobs;
    assert(numel(unique({jobs.id}))==numel(jobs),'Duplicate job IDs in manifest.');
    assert(all(cellfun(@(s) ~isempty(regexp(s,'^[A-Za-z0-9_-]+$','once')),{jobs.id})), ...
        'Job IDs must be filename-safe.');
    mask=arrayfun(@(j) strcmp(j.case,opts.Case) && (isempty(opts.Family) || strcmp(j.family_id,opts.Family)) ...
        && (~opts.BaselineOnly || j.multiplier==1), jobs);
    eligible=find(mask); plan=[]; fingerprints=struct();
    if isempty(eligible), atomic_report(out,report); return; end
    % Keep generated paths short on Windows; every context still uses tempname.
    runtimeBase=fullfile(tempdir,'cpl_dataset_runtime');
    if ~isfolder(runtimeBase), mkdir(runtimeBase); end
    report.runtime_base=runtimeBase;
    client=make_context(root,runtimeBase);
    cleanupState('client')=client;
    cases=unique({jobs(eligible).case});
    for k=1:numel(cases)
        fingerprints.(cases{k})=dataset_execution_fingerprint(root,cases{k});
        fingerprints.(cases{k}).effective_sha256='';
    end
    for index=eligible(:)'
        j=jobs(index); fp=fingerprints.(j.case);
        target=fullfile(out,'raw',[j.id '.mat']);
        if isfile(target) && opts.Resume
            names=who('-file',target);
            if any(strcmp(names,'receipt'))
                s=load(target,'receipt'); r=s.receipt;
            else
                s=load(target,'record'); r=s.record;
            end
            assert(strcmp(r.manifest_id,manifest.manifest_id) && strcmp(r.job_id,j.id), ...
                'Stale raw identity: %s',target);
            assert(isfield(r,'job') && isequaln(r.job,j),'Stored job differs: %s',target);
            compatible=strcmp(r.execution_fingerprint,fp.sha256);
            if isfield(r,'physical_fingerprint')
                compatible=strcmp(r.physical_fingerprint,fp.sha256);
            elseif any(strcmp(r.execution_fingerprint,fp.legacy_sha256))
                compatible=true;
            end
            assert(compatible,'dataset:FingerprintChanged', ...
                'Physical model/adapter changed since %s. Preserve it and use a new output directory.',target);
            if isempty(fp.effective_sha256), fp.effective_sha256=r.execution_fingerprint; end
            assert(strcmp(fp.effective_sha256,r.execution_fingerprint), ...
                'Mixed execution identities in %s.',out);
            fingerprints.(j.case)=fp;
            if opts.Resume && any(strcmp(r.status,{'ok','physical_limit'}))
                report.skipped=report.skipped+1;
                continue;
            end
        end
        plan(end+1)=index; %#ok<AGROW>
    end
    for k=1:numel(cases)
        fp=fingerprints.(cases{k});
        if isempty(fp.effective_sha256), fp.effective_sha256=fp.sha256; end
        fingerprints.(cases{k})=fp;
    end
    available=numel(plan); plan=plan(1:min(numel(plan),opts.MaxJobs));
    report.remaining_eligible=available;
    fprintf('Workers=%d | selected=%d | valid skipped=%d | scheduled at most=%d\n', ...
        opts.Workers,numel(eligible),report.skipped,numel(plan));
    if opts.Workers==1
        for index=plan
            if toc(batchClock)>=opts.WallTimeSeconds, report.stop_reason='wall_budget'; break; end
            j=jobs(index);
            fprintf('[dispatch %d/%d] %s\n',report.attempted+1,numel(plan),j.id);
            row=run_job(root,j,manifest.manifest_id,out,fingerprints.(j.case),[]);
            report=accept_result(report,row);
            report.remaining_eligible=available-report.attempted;
            if mod(report.attempted,opts.ReportEvery)==0
                report.wall_seconds=toc(batchClock); atomic_report(out,report);
            end
        end
    elseif ~isempty(plan)
        % Workers own the simulation models.
        close_context_models(client);
        assert(license('test','Distrib_Computing_Toolbox'),'Parallel Computing Toolbox is required.');
        pool=gcp('nocreate'); poolClock=tic;
        if isempty(pool)
            cluster=parcluster('Processes');
            cluster.JobStorageLocation=fullfile(runtimeBase,'pool');
            if ~isfolder(cluster.JobStorageLocation), mkdir(cluster.JobStorageLocation); end
            pool=parpool(cluster,2);
        end
        assert(~isa(pool,'parallel.ThreadPool') && pool.NumWorkers==2 ...
            && isa(pool.Cluster,'parallel.cluster.Local'), ...
            'Use a local process pool with exactly two workers; close a different existing pool first.');
        report.pool_start_seconds=toc(poolClock);
        contexts=parallel.pool.Constant(@() make_context(root,runtimeBase),@cleanup_context);
        cleanupState('contexts')=contexts;
        futures=parallel.FevalFuture.empty(1,0);
        cleanupState('futures')=futures;
        next=1;
        try
            while next<=numel(plan) || ~isempty(futures)
                while numel(futures)<2 && next<=numel(plan) && toc(batchClock)<opts.WallTimeSeconds
                    j=jobs(plan(next));
                    fprintf('[dispatch %d/%d] %s | elapsed %.1f min\n',next,numel(plan),j.id,toc(batchClock)/60);
                    futures(end+1)=parfeval(pool,@run_job,1,root,j,manifest.manifest_id, ...
                        out,fingerprints.(j.case),contexts); %#ok<AGROW>
                    cleanupState('futures')=futures;
                    next=next+1;
                end
                if isempty(futures), break; end
                [which,row]=fetchNext(futures,1);
                if isempty(which), drawnow limitrate; continue; end
                futures(which)=[];
                cleanupState('futures')=futures;
                report=accept_result(report,row);
                report.remaining_eligible=available-report.attempted;
                if mod(report.attempted,opts.ReportEvery)==0
                    report.wall_seconds=toc(batchClock); atomic_report(out,report);
                end
            end
        catch err
            stop_futures(futures);
            report.stop_reason='worker_or_infrastructure_error';
            report.error=getReport(err,'extended','hyperlinks','off');
            report.wall_seconds=toc(batchClock); atomic_report(out,report);
            rethrow(err);
        end
        if next<=numel(plan), report.stop_reason='wall_budget'; end
    end
    report.remaining_eligible=available-report.attempted;
    if strcmp(report.stop_reason,'completed') && report.remaining_eligible>0
        report.stop_reason='max_jobs';
    end
    report.wall_seconds=toc(batchClock);
    atomic_report(out,report);
    fprintf('Completed=%d failed/warning=%d skipped=%d remaining=%d | wall %.2f h\n', ...
        report.completed,report.failed,report.skipped,report.remaining_eligible,report.wall_seconds/3600);
end

% DATASET_JOB_BEGIN
function row=run_job(root,job,manifestID,out,fp,contexts)
    jobClock=tic;
    setupSeconds=0;
    if ~isempty(contexts), context=contexts.Value; setupSeconds=context.setup_seconds; end
    record=struct('manifest_id',manifestID,'job_id',job.id,'status','failed','error','', ...
        'matlab_release',version('-release'),'execution_fingerprint',fp.effective_sha256, ...
        'physical_fingerprint',fp.sha256,'fingerprint_schema',2,'fingerprint_files',{fp.files}, ...
        'job',job,'created_utc',char(datetime('now','TimeZone','UTC')), ...
        'timing',struct('sim_call_seconds',NaN,'worker_setup_seconds',setupSeconds));
    lastwarn('');
    try
        record=execute_case1(root,job,record);
        record=review_record(record,job);
    catch err
        record.error=getReport(err,'extended','hyperlinks','off');
        fprintf(2,'Job %s: %s\n',job.id,err.message);
    end
    models={'Case1_Single_CPL_Instability'};
    for k=1:numel(models)
        if bdIsLoaded(models{k}), close_system(models{k},0); end
    end
    record.timing.before_save_seconds=toc(jobClock);
    target=fullfile(out,'raw',[job.id '.mat']);
    tempFile=[tempname(fullfile(out,'raw')) '.mat'];
    saveClock=tic;
    receipt=struct('manifest_id',manifestID,'job_id',job.id,'job',job, ...
        'status',record.status,'execution_fingerprint',fp.effective_sha256,'physical_fingerprint',fp.sha256);
    save(tempFile,'record','receipt','-v7'); movefile(tempFile,target,'f');
    row=struct('job_id',job.id,'status',record.status,'total_seconds',toc(jobClock), ...
        'sim_call_seconds',record.timing.sim_call_seconds,'save_seconds',toc(saveClock), ...
        'worker_setup_seconds',setupSeconds);
end
% DATASET_JOB_END

function report=accept_result(report,row)
    report.attempted=report.attempted+1;
    if any(strcmp(row.status,{'ok','physical_limit'}))
        report.completed=report.completed+1;
    else
        report.failed=report.failed+1;
    end
    report.jobs(end+1)=row;
    fprintf('[finished] %s | %s | task %.1f s | sim %.1f s\n', ...
        row.job_id,row.status,row.total_seconds,row.sim_call_seconds);
end

function context=make_context(root,runtimeBase)
    setupClock=tic;
    oldConfig=Simulink.fileGenControl('getConfig');
    oldFilegen=struct('CacheFolder',oldConfig.CacheFolder,'CodeGenFolder',oldConfig.CodeGenFolder);
    context=struct('old_path',path,'old_dir',pwd,'old_env',{{getenv('TEMP'),getenv('TMP'),getenv('TMPDIR')}}, ...
        'old_java_temp',char(java.lang.System.getProperty('java.io.tmpdir')), ...
        'old_filegen',oldFilegen, ...
        'old_models',{find_system('type','block_diagram')});
    context.folder=tempname(runtimeBase);
    mkdir(context.folder);
    try
        for name={'temp','cache','codegen'}, mkdir(fullfile(context.folder,name{1})); end
        temp=fullfile(context.folder,'temp');
        setenv('TEMP',temp); setenv('TMP',temp); setenv('TMPDIR',temp);
        java.lang.System.setProperty('java.io.tmpdir',temp);
        Simulink.fileGenControl('set','CacheFolder',fullfile(context.folder,'cache'), ...
            'CodeGenFolder',fullfile(context.folder,'codegen'),'createDir',true);
        addpath(fullfile(root,'development','dataset'));
        addpath(fullfile(root,'development','common'));
        addpath(fullfile(root,'CPL'));
        cd(context.folder);
        context.setup_seconds=toc(setupClock);
    catch err
        cleanup_context(context); rethrow(err);
    end
end

function cleanup_context(context)
    close_context_models(context);
    cd(context.old_dir); path(context.old_path);
    names={'TEMP','TMP','TMPDIR'};
    for k=1:3, setenv(names{k},context.old_env{k}); end
    java.lang.System.setProperty('java.io.tmpdir',context.old_java_temp);
    Simulink.fileGenControl('set','CacheFolder',context.old_filegen.CacheFolder, ...
        'CodeGenFolder',context.old_filegen.CodeGenFolder,'createDir',true);
end

function close_context_models(context)
    current=find_system('type','block_diagram');
    for k=1:numel(current)
        if ~any(strcmp(current{k},context.old_models))
            try close_system(current{k},0); catch, end
        end
    end
end

function stop_futures(futures)
    if isempty(futures), return; end
    cancel(futures); wait(futures);
end

function cleanup_all(state)
    % Single callback: MATLAB does not order independent onCleanup objects.
    if state('done'), return; end
    state('done')=true;
    try
        stop_futures(state('futures'));
    catch err
        warning('dataset:LockRetained','Could not confirm workers stopped; lock retained: %s',err.message);
        return;
    end
    contexts=state('contexts');
    if ~isempty(contexts), delete(contexts); end
    client=state('client');
    if ~isempty(client), cleanup_context(client); end
    lockPath=state('lock');
    if isfolder(lockPath), rmdir(lockPath); end
end

function atomic_report(out,report)
    temp=[tempname(out) '.mat'];
    save(temp,'report','-v7'); movefile(temp,fullfile(out,'matlab_run_report.mat'),'f');
    temp=[tempname(out) '.json'];
    fid=fopen(temp,'w'); assert(fid>=0,'Cannot write run report.');
    guard=onCleanup(@() fclose(fid));
    fwrite(fid,jsonencode(report),'char'); clear guard;
    movefile(temp,fullfile(out,'matlab_run_report.json'),'f');
end

% DATASET_REVIEW_BEGIN
function record=review_record(record,job)
    [record.warning,record.warning_id]=lastwarn;
    if ~isempty(record.warning) || ~isempty(record.warning_id)
        record.warnings(end+1)=struct('identifier',record.warning_id, ...
            'message',record.warning,'source','lastwarn');
    end
    [blocking,record.warning_reviewed,record.warning_review_basis]= ...
        dataset_classify_warnings(record.warnings,record);
    if blocking
        record.status='simulation_warning';
    else
        record.status='ok';
        if record.time(end)<job.protocol.Tstop-2*job.protocol.Ts
            record.status='physical_limit';
        end
    end
end
% DATASET_REVIEW_END

% DATASET_PHYSICS_BEGIN
function record = execute_case1(root,job,record)
    mdl='Case1_Single_CPL_Instability';
    f=fullfile(root,'development','case1','models',[mdl '.slx']);
    assert(isfile(f), 'Build Case1 first: build_case1_model()');
    load_system(f);
    p=job.params; pr=job.protocol;
    set_param([mdl '/RsLs'],'Resistance',num2str(p.Rs,17),'Inductance',num2str(p.Ls,17));
    set_param([mdl '/Cdc'],'Capacitance',num2str(p.Cdc,17));
    set_param([mdl '/Vsrc'],'Amplitude',num2str(p.Vsrc,17));
    set_param([mdl '/CPL'],'CPL_Mode',num2str(p.mode), 'Ts',num2str(pr.Ts,17));
    % Probe around the high-voltage equilibrium when the SPS block supports ICs.
    % Whether ICs can be set is recorded; no claim of equilibrium initialization otherwise.
    initialPower=p.P;
    if isfield(pr,'supply_test')
        initialPower=initialPower/job.multiplier;
    end
    disc=p.Vsrc^2-4*p.Rs*initialPower;
    record.equilibrium_initialized=false;
    if disc>0
        v=(p.Vsrc+sqrt(disc))/2;
        a=set_initial([mdl '/Cdc'],'InitialVoltage','SetvC0',v);
        b=set_initial([mdl '/RsLs'],'InitialCurrent','SetiL0',initialPower/v);
        record.equilibrium_initialized=a && b;
    end
    in=configure_run(mdl,pr);
    attach_stop(mdl,[mdl '/Vmt'],p.Vsrc,pr);
    in=replace_power_source(in,[mdl '/Pref'],'dataset_pref1',p.P,job);
    simClock=tic; % DATASET_TIMING
    so=sim(in);
    record.timing.sim_call_seconds=toc(simClock); % DATASET_TIMING
    record=collect_simulation_diagnostics(so,record);
    mapping={'Vsrc','sim_V_src';'Vbus','sim_V_bus';'Isrc_raw','sim_I_src'; ...
        'Icpl','sim_I_cpl';'Icap_raw','sim_I_cap';'Icmd','sim_I_cmd';'limit','sim_limit'};
    record=extract_signals(so,mapping,record);
    % Sensor signs verified from Isrc_raw + Icpl + Icap_raw = 0.
    record=dataset_normalize_case1_currents(record);
    record.Pref=power_trace(record.time,p.P,job);
    record.enable=ones(size(record.time));
    record.Pcpl=record.Vbus.*record.Icpl;
    record=validate_record(record,p.Vsrc,{'Vbus'});
end

function in=configure_run(mdl,p)
    set_param(mdl,'FastRestart','off');
    pg=find_system(mdl,'SearchDepth',2,'FindAll','on','Name','powergui');
    for k=1:numel(pg)
        set_param(pg(k),'SimulationMode','Discrete','SampleTime',num2str(p.Ts,17));
    end
    in=Simulink.SimulationInput(mdl);
    in=in.setModelParameter('Solver','ode3','SolverType','Fixed-Step', ...
        'FixedStep',num2str(p.Ts,17),'StopTime',num2str(p.Tstop,17), ...
        'ReturnWorkspaceOutputs','on','SaveOutput','off');
end

function attach_stop(sys,voltageBlock,vnom,p)
    % Preserve early valid instability data instead of integrating into numerical blow-up.
    % This is a trace termination limit, NOT a proof of small-signal instability.
    [~,tag]=fileparts(voltageBlock); prefix=[sys '/dataset_stop_' tag];
    add_block('simulink/Sources/Clock',[prefix '_clock']);
    add_block('simulink/Signal Routing/Mux',[prefix '_mux'],'Inputs','2');
    add_block('simulink/User-Defined Functions/Fcn',[prefix '_condition'], ...
        'Expr',sprintf('(u(2)>%.17g)*((u(1)<%.17g)+(u(1)>%.17g))', ...
        p.operation_end,.2*vnom,3*vnom));
    add_block('simulink/Sinks/Stop Simulation',[prefix '_stop']);
    a=get_param(voltageBlock,'PortHandles'); b=get_param([prefix '_clock'],'PortHandles');
    c=get_param([prefix '_mux'],'PortHandles'); d=get_param([prefix '_condition'],'PortHandles');
    e=get_param([prefix '_stop'],'PortHandles');
    add_line(sys,a.Outport(1),c.Inport(1),'autorouting','on');
    add_line(sys,b.Outport(1),c.Inport(2),'autorouting','on');
    add_line(sys,c.Outport(1),d.Inport(1),'autorouting','on');
    add_line(sys,d.Outport(1),e.Inport(1),'autorouting','on');
end

function in=replace_power_source(in,block,varName,power,job)
    sys=get_param(block,'Parent'); ph=get_param(block,'PortHandles');
    line=get_param(ph.Outport(1),'Line'); targets=get_param(line,'DstPortHandle');
    assert(all(targets>0),'Unconnected power reference: %s',block);
    pos=get_param(block,'Position'); delete_line(line); delete_block(block);
    add_block('simulink/Sources/From Workspace',block,'Position',pos, ...
        'VariableName',varName,'Interpolate','off','OutputAfterFinalValue','Holding final value');
    ph=get_param(block,'PortHandles');
    for k=1:numel(targets), add_line(sys,ph.Outport(1),targets(k),'autorouting','on'); end
    t=(0:job.protocol.Ts:job.protocol.Tstop)';
    in=in.setVariable(varName,timeseries(power_trace(t,power,job),t));
end

function v=power_trace(t,power,job)
    v=power*ones(size(t));
    if isfield(job.protocol,'supply_test')
        q=job.protocol.supply_test;
        baseline=power/job.multiplier;
        ramp=min(max((t-q.ramp_start)/(q.ramp_end-q.ramp_start),0),1);
        v=baseline+(power-baseline)*ramp;
        if strcmp(job.case,'case1') && isfield(q,'observation_pulse')
            pulse=q.observation_pulse;
            active=t>=pulse.start & t<pulse.stop;
            v(active)=baseline*(1+pulse.fraction);
        end
        return;
    end
    % Shared operational transient supplies informative recovery observations.
    % The later, smaller probe is independent label-only data.
    active=t>=job.protocol.operation_start & t<job.protocol.operation_end;
    v(active)=power*(1+job.protocol.operation_fraction);
    if strcmp(job.variant,'probe')
        active=t>=job.protocol.probe_start & t<job.protocol.probe_end;
        v(active)=power*(1+job.protocol.pulse_fraction);
    end
end

function ok=set_initial(block,valueName,switchName,value)
    d=get_param(block,'DialogParameters'); ok=false;
    if isfield(d,valueName) && isfield(d,switchName)
        set_param(block,switchName,'on',valueName,num2str(value,17)); ok=true;
    end
end

function record=extract_signals(so,mapping,record)
    for k=1:size(mapping,1)
        ts=so.get(mapping{k,2});
        assert(isa(ts,'timeseries'),'Missing timeseries: %s',mapping{k,2});
        t=ts.Time(:); v=double(ts.Data(:));
        assert(numel(t)==numel(v) && all(diff(t)>0),'Invalid time axis: %s',mapping{k,2});
        if k==1
            record.time=t;
        else
            assert(t(1)<=record.time(1) && t(end)>=record.time(end), ...
                'Signal does not cover observation time: %s',mapping{k,2});
            v=interp1(t,v,record.time,'linear');
        end
        assert(all(isfinite(v)),'Nonfinite signal: %s',mapping{k,2});
        record.(mapping{k,1})=v;
    end
end

function record=validate_record(record,vnom,names)
    for k=1:numel(names)
        v=record.(names{k});
        assert(max(abs(v))<20*vnom,'Numerical divergence in %s',names{k});
    end
end

function restore_session(oldPath,oldDir,models)
    for k=1:numel(models)
        if bdIsLoaded(models{k}), close_system(models{k},0); end
    end
    cd(oldDir); path(oldPath);
end

function record=collect_simulation_diagnostics(so,record)
    % Read all simulation warnings: a later compatibility message must not hide
    % an earlier solver warning. Store plain text for portable -v7 MAT files.
    metadata=so.SimulationMetadata.TimingInfo; % DATASET_TIMING
    names={'InitializationElapsedWallTime','ExecutionElapsedWallTime','TerminationElapsedWallTime','TotalElapsedWallTime'}; % DATASET_TIMING
    for kk=1:numel(names), if isfield(metadata,names{kk}), record.timing.(names{kk})=metadata.(names{kk}); end, end % DATASET_TIMING
    info=so.SimulationMetadata.ExecutionInfo;
    assert(isempty(info.ErrorDiagnostic), ...
        'Simulation reported an error diagnostic. Inspect the Simulink Diagnostic Viewer.');
    record.simulation_stop_event=char(info.StopEvent);
    record.warnings=struct('identifier',{},'message',{},'source',{});
    for k=1:numel(info.WarningDiagnostics)
        diagnostic=info.WarningDiagnostics(k).Diagnostic;
        record.warnings(end+1)=struct('identifier',char(diagnostic.identifier), ...
            'message',char(diagnostic.message),'source','SimulationMetadata');
    end
end

% DATASET_PHYSICS_END
