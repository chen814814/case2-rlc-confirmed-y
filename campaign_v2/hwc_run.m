function hwc_run(base,maxCandidates,rankPlanPath,rankCheckPath,benchmarkIdsPath)
% Independent v2 campaign under D:\HWC\v2; original Pilot is immutable.
if nargin<2,maxCandidates=Inf;end
ranked=nargin==4;
benchmark=nargin==5;
base=char(java.io.File(base).getCanonicalPath());code=fullfile(base,'code');
addpath(fullfile(code,'campaign'));
addpath(fullfile(code,'development','case2','rlc'));
addpath(fullfile(code,'development','dataset'));
assert(strcmp(version('-release'),'2023b'),'Requires MATLAB R2023b.');
installed=ver;
assert(any(strcmp({installed.Name},'Simulink')),'Simulink is not installed.');
assert(any(strcmp({installed.Name},'Simscape')),'Simscape is not installed.');
assert(any(strcmp({installed.Name},'Simscape Electrical')),'Simscape Electrical is not installed.');
assert(~isempty(which('sps_lib')),'Specialized Power Systems library (sps_lib) is unavailable.');
model=fullfile(code,'models','Case2_RLC_CPL.slx');
protocol=jsondecode(fileread(fullfile(code,'data','protocol.json')));
pool=jsondecode(fileread(fullfile(code,'data','candidates.json')));
assert(strcmp(protocol.schema,'hwc_confirmed_y_protocol_v2') && ...
    strcmp(pool.schema,'hwc_candidate_pool_v2') && numel(pool.candidates)>=protocol.goal_new);
assert(strcmp(case2_rlc_sha256(model),protocol.model_sha256),'Model SHA-256 mismatch.');
assert(abs(protocol.supply.ramp_end-protocol.supply.ramp_start-.002)<1e-12);
assert(isequal(protocol.observation.Ts(:),[1e-5;5e-6]));
assert(protocol.goal_new==276 && protocol.width==.005);
folders={'results','results/raw','results/outcomes', ...
    'results/qualification','results/qualification_results','runtime','logs'};
for k=1:numel(folders),folder=fullfile(base,folders{k});if ~isfolder(folder),mkdir(folder);end,end
identity=code_identity(code);
identityFile=fullfile(base,'results','identity.json');
if isfile(identityFile)
    saved=jsondecode(fileread(identityFile));
    assert(strcmp(saved.sha256,identity.sha256), ...
        'V2 code, plan or model changed; restore frozen D:\HWC\v2\code.');
else
    atomic_json(identityFile,identity);
end
old=jsondecode(fileread(fullfile(code,'data','old_confirmed_24.json')));
assert(numel(old)==24 && all(strcmp({old.tier},'confirmed')));
indices=1:numel(pool.candidates);
if benchmark
    assert(isfile(fullfile(base,'benchmark.marker')), ...
        'Benchmark candidate selection requires an isolated worker.');
    chosen=cellstr(string(jsondecode(fileread(benchmarkIdsPath))));
    [found,indices]=ismember(chosen,{pool.candidates.id});
    assert(~isempty(chosen) && all(found) && numel(unique(indices))==numel(indices) ...
        && ~any(strcmp(chosen,'N0001')), 'Invalid benchmark candidate selection.');
elseif ranked
    plan=jsondecode(fileread(rankPlanPath));
    assert(strcmp(plan.schema,'hwc_v2_restoration_schedule_v1'));
    [found,indices]=ismember(cellstr(string(plan.candidate_ids)),{pool.candidates.id});
    assert(all(found) && isequal(sort(indices(:))',(1:numel(pool.candidates))), ...
        'Rank schedule must be a permutation of the frozen candidate pool.');
end
guard=case2_rlc_context(code,fullfile(base,'runtime')); %#ok<NASGU>
try
attempts=0;sessionStart=tic;outcomes=fullfile(base,'results','outcomes');
limit=min(numel(indices),maxCandidates);
k=0;
while k<limit
    k=k+1;
    done=dir(fullfile(outcomes,'*.json'));
    accepted=0;
    excluded=feature_exclusions(base);
    for j=1:numel(done)
        row=jsondecode(fileread(fullfile(done(j).folder,done(j).name)));
        accepted=accepted+(strcmp(row.status,'confirmed') && ...
            ~any(strcmp(row.state_id,excluded)));
    end
    if ~benchmark && accepted>=protocol.goal_new && balance_pass(outcomes,excluded)
        if ~ranked || rank_pass(base,rankPlanPath,rankCheckPath),break;end
        pending=indices(k:limit);
        test=strcmp({pool.candidates(pending).cohort},'test');
        ids=string({pool.candidates(pending).id})+".json";
        next=find(test & ~ismember(ids,string({done.name})),1);
        if isempty(next),break;end
        % Once the Y target is met, spend the remaining simulations on test controls.
        j=k+next-1;
        selected=indices(j);
        indices(k+1:j)=indices(k:j-1);
        indices(k)=selected;
    end
    candidate=pool.candidates(indices(k));terminal=fullfile(outcomes,[candidate.id '.json']);
    if isfile(terminal),continue;end
    progress(base,k,numel(pool.candidates),accepted,attempts,'input_qualification',candidate.id);
    try
        [result,attempts]=run_candidate(base,model,protocol,candidate,attempts,k,accepted,numel(pool.candidates));
    catch err
        progress(base,k,numel(pool.candidates),accepted,attempts,'BLOCKED',candidate.id);
        rethrow(err);
    end
    if k==1 && ~benchmark
        assert(strcmp(candidate.id,'N0001'),'Pilot reference candidate changed.');
        priorPath=fullfile(fileparts(base),'results','outcomes','N0001.json');
        assert(isfile(priorPath),'Original N0001 outcome missing: %s',priorPath);
        prior=jsondecode(fileread(priorPath));
        assert(strcmp(result.status,'confirmed') && strcmp(prior.status,'confirmed') && ...
            abs(result.lambda_low-prior.lambda_low)<1e-9 && ...
            abs(result.lambda_high-prior.lambda_high)<1e-9 && ...
            abs(result.Y-prior.Y)<1e-10, ...
            'V2 pilot disagreed with confirmed v1 Y. Full run is BLOCKED.');
        referenceObservations=cellstr(string(prior.observation_paths));
        a=load(referenceObservations{2},'record');
        b=load(result.observation_paths{2},'record');
        assert(a.record.usable && b.record.usable && ...
            numel(a.record.time)==numel(b.record.time) && ...
            max(abs(a.record.time(:)-b.record.time(:)))<1e-10, ...
            'V2 pilot independent observation differs in time or physics.');
        signals={'Vbus1','Vbus2','V1','V2','Ifeed1','Ifeed2', ...
            'I1','I2','Icap1','Icap2','Itru','Pref1','Pref2'};
        scales=[repmat(protocol.nominal.Vnom,1,4), ...
            repmat(protocol.nominal.Imax1,1,6),150,1400,1400];
        discrepancy=0;
        for signal=1:numel(signals)
            name=signals{signal};
            x=a.record.(name);y=b.record.(name);x=x(:);y=y(:);
            assert(numel(x)==numel(y),'V2 pilot observation signal length differs.');
            discrepancy=max(discrepancy,sqrt(mean((x-y).^2))/scales(signal));
        end
        assert(discrepancy<=protocol.observation.timestep_nominal_rms_tolerance, ...
            'V2 pilot observation differs from original beyond input tolerance.');
        atomic_json(fullfile(base,'results','pilot_verified.json'), ...
            struct('schema','hwc_v2_pilot_equivalence_v1','reference',priorPath, ...
            'lambda_low',result.lambda_low,'lambda_high',result.lambda_high, ...
            'Y',result.Y,'new_simulations',result.simulation_attempts_this_session, ...
            'wall_seconds',toc(sessionStart), ...
            'max_observation_normalized_RMS',discrepancy));
        fprintf('V2 PILOT PASSED: N0001 matches v1 confirmed Y and interval.\n');
    end
    atomic_json(terminal,result);
    if strcmp(result.status,'confirmed'),accepted=accepted+1;end
    write_labels(base,old);
    fprintf('Candidate %s: %s (%s); NEW CONFIRMED %d/%d; total %d/%d; elapsed %.1f h\n', ...
        candidate.id,result.status,result.reason,accepted,protocol.goal_new, ...
        24+accepted,24+protocol.goal_new,toc(sessionStart)/3600);
    progress(base,k,numel(pool.candidates),accepted,attempts,result.status,candidate.id);
end
done=dir(fullfile(outcomes,'*.json'));
accepted=0;
excluded=feature_exclusions(base);
for j=1:numel(done)
    row=jsondecode(fileread(fullfile(done(j).folder,done(j).name)));
    accepted=accepted+(strcmp(row.status,'confirmed') && ...
        ~any(strcmp(row.state_id,excluded)));
end
if benchmark
    assert(numel(done)==numel(indices),'An assigned benchmark candidate did not finish.');
    status='BENCHMARK_COMPLETE';
elseif accepted>=protocol.goal_new && balance_pass(outcomes,excluded)
    if ranked && ~rank_pass(base,rankPlanPath,rankCheckPath)
        status='Y_TARGET_MET_TEST_RANK_TARGET_PENDING';
    else
        status='TARGET_300_CONFIRMED_LABELS_PENDING_GRAPH_AUDIT';
    end
elseif numel(done)==numel(pool.candidates)
    status='CANDIDATE_POOL_EXHAUSTED_PENDING_GRAPH_AUDIT';
else
    status='PAUSED_RESUME_AVAILABLE';
end
write_labels(base,old);
progress(base,numel(done),numel(pool.candidates),accepted,attempts,status,'');
fprintf('HWC STATUS: %s; new confirmed %d/%d; combined %d/%d; candidates finished %d/%d\n', ...
    status,accepted,protocol.goal_new,24+accepted,24+protocol.goal_new,numel(done),numel(pool.candidates));
catch err
    release_v2_model();
    clear guard;
    rethrow(err);
end
release_v2_model();
clear guard;
end

function release_v2_model()
mdl='Case2_RLC_CPL';
if ~bdIsLoaded(mdl),return;end
if strcmp(get_param(mdl,'FastRestart'),'on')
    set_param(mdl,'FastRestart','off');
end
assert(strcmp(get_param(mdl,'FastRestart'),'off'), ...
    'Fast Restart must be disabled before closing the model.');
close_system(mdl,0);
end

function [result,attempts]=run_candidate(base,model,c,s,attempts,index,accepted,total)
result=struct('state_id',s.id,'status','rejected','reason','unknown', ...
    'lambda_low',[],'lambda_high',[],'Y',[],'protocol_key',c.protocol_key, ...
    'parameters',s.parameters,'factors',s.factors,'cohort',s.cohort, ...
    'observation_paths',{{}},'endpoint_paths',{{}}, ...
    'simulation_attempts_this_session',0);
first=attempts;
o=cell(1,2);paths=cell(1,2);
for step=1:2
    [o{step},paths{step},n]=job(base,model,c,s,'observation',1,step);
    attempts=attempts+n;
    progress(base,index,total,accepted,attempts,'input_qualification',s.id);
end
result.observation_paths=paths;
gate=hwc_input_gate(o{1},o{2},c.observation,c.nominal);
if ~gate.passed
    result.reason=gate.reason;result.simulation_attempts_this_session=attempts-first;
    return;
end
python=getenv('HWC_PYTHON_EXE');
assert(isfile(python),'Network input verifier Python executable missing.');
spec=fullfile(base,'results','qualification',[s.id '.json']);
atomic_json(spec,struct('state_id',s.id,'parameters',s.parameters, ...
    'observation_paths',{paths}));
verifier=fullfile(base,'code','assemble_v2','qualify.py');
command=sprintf('"%s" "%s" --base "%s" --spec "%s"', ...
    python,verifier,fileparts(base),spec);
[exitCode,verificationOutput]=system(command);
assert(exitCode==0,'Graph input verifier failed: %s',verificationOutput);
qualifiedPath=fullfile(base,'results','qualification_results',[s.id '.json']);
qualified=jsondecode(fileread(qualifiedPath));
assert(strcmp(qualified.state_id,s.id),'Graph input verifier state mismatch.');
if ~qualified.passed
    result.reason=['network_input_rejected: ' qualified.reason];
    result.simulation_attempts_this_session=attempts-first;
    return;
end
fprintf('[graph input passed] %s\n',s.id);
low=[];high=[];coarseLow=[];coarseHigh=[];metricLow=[];metricHigh=[];
lowPath='';highPath='';
for k=1:numel(c.guards)
    lambda=c.guards(k);
    [r,path,n]=job(base,model,c,s,'supply',lambda,1);
    attempts=attempts+n;progress(base,index,total,accepted,attempts,'coarse_guards',s.id);
    m=hwc_classify(r,supply(c),c.envelope);
    if strcmp(m.status,'unknown')
        result.reason=sprintf('unknown_guard_lambda_%.6f',lambda);return;
    end
    if strcmp(m.status,'pass')
        low=lambda;coarseLow=r;metricLow=m;lowPath=path;
    else
        if isempty(low),result.reason='left_censored_baseline_fail';return;end
        high=lambda;coarseHigh=r;metricHigh=m;highPath=path;break;
    end
end
if isempty(high),result.reason='right_censored_no_failure_up_to_2p25';return;end
while high-low>c.width+1e-10
    mid=round((low+high)/(2*c.lambda_tick))*c.lambda_tick;
    assert(mid>low+1e-10 && mid<high-1e-10,'Refinement grid exhausted.');
    [r,path,n]=job(base,model,c,s,'supply',mid,1);
    attempts=attempts+n;progress(base,index,total,accepted,attempts,'boundary_refinement',s.id);
    m=hwc_classify(r,supply(c),c.envelope);
    if strcmp(m.status,'unknown')
        result.reason=sprintf('unknown_refinement_lambda_%.6f',mid);return;
    end
    if strcmp(m.status,'pass'),low=mid;coarseLow=r;metricLow=m;lowPath=path;
    else,high=mid;coarseHigh=r;metricHigh=m;highPath=path;end
end
fine=cell(1,2);finePaths=cell(1,2);
for k=1:2
    lambda=low;if k==2,lambda=high;end
    [fine{k},finePaths{k},n]=job(base,model,c,s,'supply',lambda,2);
    attempts=attempts+n;progress(base,index,total,accepted,attempts,'endpoint_confirmation',s.id);
end
coarse={coarseLow,coarseHigh};metrics={metricLow,metricHigh};
for k=1:2
    m=hwc_classify(fine{k},supply(c),c.envelope);
    if ~paired(coarse{k},fine{k},metrics{k},m,c)
        result.reason=sprintf('endpoint_%d_timestep_or_criterion_disagreement',k);
        result.lambda_low=low;result.lambda_high=high;return;
    end
end
if ~strcmp(metrics{1}.status,'pass') || ~strcmp(metrics{2}.status,'fail')
    result.reason='endpoint_states_not_pass_then_fail';return;
end
result.status='confirmed';result.reason='full_grid_first_loss_10us_5us_and_independent_X';
result.lambda_low=low;result.lambda_high=high;result.Y=2/(low+high);
result.endpoint_paths={lowPath,highPath,finePaths{1},finePaths{2}};
result.simulation_attempts_this_session=attempts-first;
end

function tf=paired(a,b,ma,mb,c)
tf=false;
if ~a.usable || ~b.usable || ~strcmp(ma.status,mb.status) ...
        || ~strcmp(ma.steady,mb.steady) || ~strcmp(ma.aviation,mb.aviation) ...
        || ~strcmp(ma.early,mb.early),return;end
q=supply(c);p=case2_rlc_pair_outcomes(a,b,a.parameters,q,a.multiplier);
if strcmp(p.state,'unknown'),return;end
if max(abs(ma.lower_margin_V-mb.lower_margin_V))>c.envelope.step_margin_tolerance_V ...
        || max(abs(ma.upper_margin_V-mb.upper_margin_V))>c.envelope.step_margin_tolerance_V ...
        || max(abs(ma.early_longest_s-mb.early_longest_s))>5e-5,return;end
tf=true;
end

function q=supply(c)
q=c.supply;
end

function [record,path,created]=job(base,model,c,s,kind,lambda,step)
created=0;
for attempt=1:c.maximum_attempts_per_job
    name=job_name(s.id,kind,lambda,step,attempt);
    path=fullfile(base,'results','raw',name);
    if isfile(path)
        loaded=load(path,'record');record=loaded.record;
        assert(strcmp(record.state_id,s.id) && strcmp(record.kind,kind) ...
            && abs(record.multiplier-lambda)<1e-10 && ...
            isequaln(record.parameters,s.parameters) && ...
            abs(record.Ts-c.observation.Ts(step))<1e-12, ...
            'Cached MAT identity mismatch: %s',path);
    else
        pr=c.observation;
        if strcmp(kind,'supply'),pr.Tstop=c.supply.Tstop;pr.supply=c.supply;end
        fprintf('[%s] %s, lambda %.6f, Ts %.3g us\n',kind,s.id,lambda,c.observation.Ts(step)*1e6);
        clock=tic;
        record=case2_rlc_simulate(model,s.parameters,pr,c.observation.Ts(step),kind,lambda);
        simulateAndCollect=toc(clock);
        clock=tic;
        record.state_id=s.id;record.job_id=name(1:end-4);record.step_index=step;
        if strcmp(kind,'supply')
            record.supply_outcome=case2_rlc_supply_outcome(record,s.parameters,c.supply,lambda);
            record.label_metrics=hwc_classify(record,c.supply,c.envelope);
        end
        classifySeconds=toc(clock);
        tmp=[tempname(fullfile(base,'runtime')) '.mat'];
        % Each single record is below the 2 GB v7 limit. v7 can be read by
        % the exact Python feature extractor used for the old graph dataset.
        clock=tic;
        save(tmp,'record','-v7');movefile(tmp,path,'f');created=created+1;
        writeSeconds=toc(clock);
        fprintf('[timing] %s: sim_s=%.3f setup_collect_s=%.3f classify_s=%.3f mat_write_s=%.3f\n', ...
            name,record.simulation_seconds,simulateAndCollect-record.simulation_seconds, ...
            classifySeconds,writeSeconds);
        fprintf('[saved] %s; usable=%d; %s\n',path,record.usable,record.status);
    end
    if record.usable,return;end
end
end

function name=job_name(id,kind,lambda,step,attempt)
if strcmp(kind,'observation')
    name=sprintf('%s__observation_dt%d_a%d.mat',id,step,attempt);
else
    name=sprintf('%s__C2ms__k%d_dt%d_a%d.mat',id,round(lambda/1e-6),step,attempt);
end
end

function progress(base,index,total,accepted,attempts,stage,state)
path=fullfile(base,'results','progress.json');
value=struct('status',stage,'candidate',state,'candidate_index',index, ...
    'candidate_pool',total,'new_confirmed',accepted,'new_goal',276, ...
    'original_confirmed',24,'combined_confirmed',24+accepted, ...
    'simulations_this_session',attempts, ...
    'updated_local',char(datetime('now','Format','yyyy-MM-dd HH:mm:ss')));
atomic_json(path,value);
end

function write_labels(base,old)
directory=fullfile(base,'results','outcomes');files=dir(fullfile(directory,'*.json'));
new=struct([]);
for k=1:numel(files)
    r=jsondecode(fileread(fullfile(files(k).folder,files(k).name)));
    if strcmp(r.status,'confirmed'),new=[new;r];end %#ok<AGROW>
end

for kind=1:2
    name='confirmed_combined.csv';if kind==1,name='confirmed_new.csv';end
    file=fullfile(base,'results',name);tmp=[tempname(fullfile(base,'results')) '.csv'];
    fid=fopen(tmp,'w');assert(fid>=0);cleanup=onCleanup(@() fclose(fid));
    fprintf(fid,'source,state_id,protocol_key,lambda_low,lambda_high,Y,observation_dt1_mat,observation_dt2_mat\n');
    if kind==2
        for k=1:numel(old)
            r=old(k);
            fprintf(fid,'original,%s,%s,%.9g,%.9g,%.12g,,\n', ...
                r.physical_hash,r.protocol_key,r.lambda_low,r.lambda_high,r.Y);
        end
    end
    for k=1:numel(new)
        r=new(k);
        fprintf(fid,'new,%s,%s,%.9g,%.9g,%.12g,%s,%s\n', ...
            r.state_id,r.protocol_key,r.lambda_low,r.lambda_high,r.Y, ...
            r.observation_paths{1},r.observation_paths{2});
    end
    clear cleanup;movefile(tmp,file,'f');
end
end

function excluded=feature_exclusions(base)
path=fullfile(base,'results','feature_excluded.json');excluded=string.empty(1,0);
if isfile(path)
    data=jsondecode(fileread(path));
    assert(strcmp(data.schema,'hwc_v2_feature_exclusions_v1'));
    excluded=string(data.state_ids);
end
end

function passed=rank_pass(base,planPath,checkPath)
python=getenv('HWC_PYTHON_EXE');
command=sprintf('"%s" "%s" --check "%s" --results "%s"', ...
    python,checkPath,planPath,fullfile(base,'results'));
[exitCode,output]=system(command);
assert(ismember(exitCode,[0 3]),'Held-out restoration check failed: %s',output);
fprintf('[test restoration] %s',output);
passed=exitCode==0;
end

function passed=balance_pass(directory,excluded)
files=dir(fullfile(directory,'*.json'));
sizes=zeros(1,3);cohorts=zeros(1,3);components=zeros(1,6);
cross=0;rlc=0;names={'Rf1','Lf1','Cf1','Rf2','Lf2','Cf2'};
options={'train','val','test'};
for k=1:numel(files)
    r=jsondecode(fileread(fullfile(files(k).folder,files(k).name)));
    if ~strcmp(r.status,'confirmed') || any(strcmp(r.state_id,excluded)),continue;end
    flags=cellfun(@(name) isfield(r.factors,name),names);
    changed=sum(flags);if changed<1 || changed>3,continue;end
    sizes(changed)=sizes(changed)+1;components=components+flags;
    for j=1:3
        if strcmp(r.cohort,options{j}),cohorts(j)=cohorts(j)+1;end
    end
    if any(flags(1:3)) && any(flags(4:6)),cross=cross+1;end
    if changed==3 && any(flags([1 4])) && any(flags([2 5])) && any(flags([3 6]))
        rlc=rlc+1;
    end
end
passed=all(sizes>=[12 70 70]) && all(cohorts>=[90 20 30]) && ...
    all(components>=30) && cross>=50 && rlc>=20;
end

function value=code_identity(root)
paths=[dir(fullfile(root,'campaign','*.m'));dir(fullfile(root,'development','case2','rlc','*.m')); ...
    dir(fullfile(root,'development','dataset','*.m'));dir(fullfile(root,'data','*.json')); ...
    dir(fullfile(root,'assemble_v2','*.py'));dir(fullfile(root,'planning','*.py')); ...
    dir(fullfile(root,'models','*.slx'))];
apn=dir(fullfile(root,'development','case2','Aircraft_Power_Network','**','*'));
% ssc_build generates these files after the identity is frozen. They are
% cache artifacts, not source inputs, and must not invalidate a resume.
generated=startsWith({apn.name},'LeadAcidBattery_lib.') | ...
    contains({apn.folder},[filesep 'sscprj']);
paths=[paths;apn(~[apn.isdir] & ~generated)];
names=cell(1,numel(paths));
for k=1:numel(paths)
    p=fullfile(paths(k).folder,paths(k).name);
    names{k}=[strrep(p(numel(root)+2:end),'\','/') ':' case2_rlc_sha256(p)];
end
names=sort(names);
md=java.security.MessageDigest.getInstance('SHA-256');
md.update(typecast(uint8(strjoin(names,newline)),'int8'));
sha=lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]));
value=struct('schema','hwc_code_identity_v1','sha256',sha, ...
    'matlab_release',version('-release'),'model_sha256', ...
    case2_rlc_sha256(fullfile(root,'models','Case2_RLC_CPL.slx')));
end

function atomic_json(file,value)
tmp=[tempname(fileparts(file)) '.json'];
fid=fopen(tmp,'w');assert(fid>=0,'Cannot write %s',file);
clean=onCleanup(@() fclose(fid));fwrite(fid,jsonencode(value),'char');clear clean;
movefile(tmp,file,'f');
end
