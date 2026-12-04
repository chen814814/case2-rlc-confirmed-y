function record = case2_rlc_simulate(modelFile,p,pr,Ts,kind,multiplier)
%CASE2_RLC_SIMULATE Shared real Simulink execution for observation/supply jobs.
% No source model writes. A solver error, early guard or unchecked diagnostic is unknown.
    mdl='Case2_RLC_CPL';
    % The public v1 campaign remains untouched. This private-copy runner
    % keeps the prepared model initialized between same-state, same-step
    % loading points. The two time steps still compile independently.
    persistent cachedKey cachedApplied cachedPowergui
    key=jsonencode(struct('parameters',p,'Ts',Ts,'kind',kind,'Tstop',pr.Tstop));
    record=struct('parameters',p,'Ts',Ts,'protocol',pr,'kind',kind, ...
        'multiplier',multiplier,'status','failed','usable',false,'error','', ...
        'warnings',struct('identifier',{},'message',{},'source',{}), ...
        'matlab_release',version('-release'),'simulation_seconds',NaN);
    lastwarn('');
    try
        if ~bdIsLoaded(mdl) || ~strcmp(cachedKey,key)
            if bdIsLoaded(mdl), close_model(mdl); end
            cachedKey='';cachedApplied=[];cachedPowergui=[];
            load_system(modelFile);
            cachedApplied=case2_rlc_apply(mdl,p,Ts);
            set_param([mdl '/powergui'],'SimulationMode','Discrete','SampleTime',num2str(Ts,17));
            cachedPowergui=dataset_configure_case2_powergui(mdl);
            set_param(mdl,'FastRestart','off','SolverType','Fixed-Step','Solver','ode3', ...
                'FixedStep',num2str(Ts,17),'StopTime',num2str(pr.Tstop,17), ...
                'ReturnWorkspaceOutputs','on','SaveOutput','off');
            det=[mdl '/TRU DC Loads/Detailed'];
            attach_guard(det,pr,p.Vnom);
            setup=Simulink.SimulationInput(mdl);
            for branch=1:2
                n=num2str(branch);
                setup=replace_reference(setup,[det '/Pref_CPL' n], ...
                    ['rlc_pref' n],timeseries(zeros(2,1),[0;pr.Tstop])); %#ok<NASGU>
            end
            set_param(mdl,'FastRestart','on');
            cachedKey=key;
            fprintf('[cache initialized] %s; %s; Ts %.3g us\n',mdl,kind,Ts*1e6);
        end
        record.applied=cachedApplied;record.powergui_solver=cachedPowergui;
        det=[mdl '/TRU DC Loads/Detailed'];
        in=Simulink.SimulationInput(mdl); in=in.setVariable('Ts',Ts);
        t=(0:Ts:pr.Tstop)';
        for branch=1:2
            n=num2str(branch);
            values=power_values(t,p.(['P' n]),branch,pr,kind,multiplier);
            in=in.setVariable(['rlc_pref' n],timeseries(values,t));
        end
        clock=tic; so=sim(in); record.simulation_seconds=toc(clock);
        record=collect(so,record);
        record.case2_physics=case2_rlc_check_record(record,p,pr);
        context=record; context.job=struct('case','case2');
        [blocking,reviewed,basis]=dataset_classify_warnings(record.warnings,context);
        record.warning_reviewed=reviewed; record.warning_review_basis=basis;
        record.usable=record.case2_physics.passed && ~blocking;
        if record.usable
            record.status='ok';
        elseif ~record.case2_physics.complete
            record.status='early_stop_unknown';
        elseif ~record.case2_physics.passed
            record.status='physics_check_failed';
        else
            record.status='diagnostics_need_review';
        end
    catch err
        record.error=getReport(err,'extended','hyperlinks','off');
        fprintf(2,'RLC %s: %s\n',kind,err.message);
        % Never reuse a partially initialized model after a solver error.
        try close_model(mdl); catch, end
        cachedKey='';cachedApplied=[];cachedPowergui=[];
    end
end

function close_model(mdl)
    if bdIsLoaded(mdl)
        if strcmp(get_param(mdl,'FastRestart'),'on')
            set_param(mdl,'FastRestart','off');
        end
        assert(strcmp(get_param(mdl,'FastRestart'),'off'), ...
            'Fast Restart must be disabled before model close.');
        close_system(mdl,0);
    end
end

function in=replace_reference(in,block,name,values)
    sys=get_param(block,'Parent'); ph=get_param(block,'PortHandles');
    line=get_param(ph.Outport(1),'Line'); targets=get_param(line,'DstPortHandle');
    assert(all(targets>0),'rlc:Reference','Unconnected power reference.');
    pos=get_param(block,'Position'); delete_line(line); delete_block(block);
    add_block('simulink/Sources/From Workspace',block,'Position',pos, ...
        'VariableName',name,'Interpolate','off','OutputAfterFinalValue','Holding final value');
    ph=get_param(block,'PortHandles');
    for k=1:numel(targets), add_line(sys,ph.Outport(1),targets(k),'autorouting','on'); end
    in=in.setVariable(name,values);
end

function attach_guard(det,pr,vnom)
    for k=1:2
        n=num2str(k); prefix=[det '/RLC_Guard' n];
        add_block('simulink/Sources/Clock',[prefix '_clock']);
        add_block('simulink/Signal Routing/Mux',[prefix '_mux'],'Inputs','2');
        add_block('simulink/User-Defined Functions/Fcn',[prefix '_condition'], ...
            'Expr',sprintf('(u(2)>%.17g)*((u(1)<%.17g)+(u(1)>%.17g))', ...
            pr.voltage_guard_after,vnom*pr.voltage_guard_fraction(1),vnom*pr.voltage_guard_fraction(2)));
        add_block('simulink/Sinks/Stop Simulation',[prefix '_stop']);
        a=get_param([det '/CPL' n '_Vneg'],'PortHandles');
        b=get_param([prefix '_clock'],'PortHandles'); c=get_param([prefix '_mux'],'PortHandles');
        d=get_param([prefix '_condition'],'PortHandles'); e=get_param([prefix '_stop'],'PortHandles');
        add_line(det,a.Outport(1),c.Inport(1),'autorouting','on');
        add_line(det,b.Outport(1),c.Inport(2),'autorouting','on');
        add_line(det,c.Outport(1),d.Inport(1),'autorouting','on');
        add_line(det,d.Outport(1),e.Inport(1),'autorouting','on');
    end
end

function record=collect(so,record)
    info=so.SimulationMetadata.ExecutionInfo;
    assert(isempty(info.ErrorDiagnostic),'rlc:SimulationDiagnostic', ...
        'Simulation reported an error; inspect the Diagnostic Viewer.');
    record.stop_event=char(info.StopEvent);
    for k=1:numel(info.WarningDiagnostics)
        d=info.WarningDiagnostics(k).Diagnostic;
        record.warnings(end+1)=struct('identifier',char(d.identifier), ...
            'message',char(d.message),'source','SimulationMetadata');
    end
    [message,id]=lastwarn;
    if ~isempty(message) || ~isempty(id)
        record.warnings(end+1)=struct('identifier',id,'message',message,'source','lastwarn');
    end
    map={'Vbus1','dataset_Vbus1';'Vbus2','dataset_Vbus2'; ...
        'Ifeed1','dataset_Ifeed1';'Ifeed2','dataset_Ifeed2';'Itru','dataset_Itru'; ...
        'V1','cpl1_V_cpl';'V2','cpl2_V_cpl';'I1','cpl1_I_cpl';'I2','cpl2_I_cpl'; ...
        'Icap1','rlc_Icap1';'Icap2','rlc_Icap2';'Icmd1','cpl1_I_cmd';'Icmd2','cpl2_I_cmd'; ...
        'limit1','cpl1_limit_active';'limit2','cpl2_limit_active'};
    for k=1:size(map,1)
        ts=so.get(map{k,2});
        assert(isa(ts,'timeseries'),'rlc:Output','Missing timeseries: %s',map{k,2});
        t=ts.Time(:); values=double(ts.Data(:));
        assert(numel(t)==numel(values) && all(diff(t)>0),'rlc:Output','Invalid output time axis.');
        if k==1
            record.time=t;
        else
            assert(t(1)<=record.time(1) && t(end)>=record.time(end),'rlc:Output', ...
                'Output does not cover the reference interval: %s',map{k,2});
            values=interp1(t,values,record.time,'linear');
        end
        assert(all(isfinite(values)),'rlc:Output','Nonfinite signal: %s',map{k,2});
        record.(map{k,1})=values;
    end
    for branch=1:2
        n=num2str(branch);
        values=power_values(record.time,record.parameters.(['P' n]),branch, ...
            record.protocol,record.kind,record.multiplier);
        record.(['Pref' n])=values;
        record.(['delivered_power' n])=record.(['V' n]).*record.(['I' n]);
    end
end

function values=power_values(t,power,branch,pr,kind,multiplier)
    values=power*ones(size(t));
    if strcmp(kind,'supply')
        ramp=min(max((t-pr.supply.ramp_start)/(pr.supply.ramp_end-pr.supply.ramp_start),0),1);
        values=power*(1+(multiplier-1)*ramp);
    else
        for k=1:numel(pr.pulses)
            q=pr.pulses(k);
            if q.branch==branch
                selected=t>=q.start & t<q.end;
                values(selected)=values(selected)*(1+q.fraction);
            end
        end
    end
end
