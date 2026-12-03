function gate=hwc_input_gate(coarse,fine,protocol,nominal)
% X is from the independent, low-perturbation observation, never the Y scan.
gate=struct('passed',false,'reason','unusable_observation','step_check',struct(), ...
    'quantity_features',[]);
if ~coarse.usable || ~fine.usable,return;end
try
    paired=case2_rlc_compare_steps(coarse,fine,coarse.parameters,protocol);
    gate.step_check=paired;
    if ~paired.passed,gate.reason='observation_timestep_disagreement';return;end
    t=coarse.time(:);
    names={'Vbus1','Vbus2','V1','V2','Ifeed1','Ifeed2', ...
           'I1','I2','Icap1','Icap2','Itru','Pref1','Pref2'};
    scales=[repmat(nominal.Vnom,1,4), ...
        nominal.Imax1,nominal.Imax2,nominal.Imax1,nominal.Imax2, ...
        nominal.Imax1,nominal.Imax2,150,1400,1400];
    base=t>=protocol.baseline_window(1) & t<=protocol.baseline_window(2);
    windows=protocol.response_windows;
    if nnz(base)<10,gate.reason='missing_baseline';return;end
    q=zeros(13,10);
    for k=1:numel(names)
        v=coarse.(names{k})(:)/scales(k);
        if numel(v)~=numel(t) || any(~isfinite(v)),gate.reason='nonfinite_input';return;end
        q(k,1:2)=[mean(v(base)),std(v(base),1)];
        for j=1:2
            selected=t>=windows(j,1) & t<=windows(j,2);
            if nnz(selected)<10,gate.reason='missing_response_window';return;end
            w=v(selected);
            q(k,3+4*(j-1):6+4*(j-1))=[mean(w),std(w,1),min(w),max(w)];
        end
    end
    if any(~isfinite(q),'all'),gate.reason='nonfinite_features';return;end
    gate.quantity_features=q;
    gate.reason='independent_observation_passed';gate.passed=true;
catch error
    gate.reason=['observation_feature_error: ' error.message];
end
end
