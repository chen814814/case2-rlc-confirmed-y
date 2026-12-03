function metric = hwc_classify(record, q, envelope)
% Classify a usable supply simulation on its original integration grid.
% Final Y uses steady supply, the frozen voltage envelope, and the 22.4 V
% / 5 ms early contiguous undervoltage rule. Unknown is never a failure.
metric=struct('status','unknown','steady','unknown','aviation','unknown', ...
    'early','unknown','lower_margin_V',[NaN NaN], ...
    'upper_margin_V',[NaN NaN],'early_longest_s',[NaN NaN]);
if ~record.usable || ~isfield(record,'time'),return;end
t=record.time(:);
if t(1)>q.ramp_start || t(end)<q.Tstop-2*record.Ts ...
        || max(diff(t))>record.Ts+1e-10,return;end
steady=case2_rlc_supply_outcome(record,record.parameters,q,record.multiplier);
metric.steady=steady.state;
if strcmp(metric.steady,'unknown'),return;end
elapsed=[envelope.lower_knots_s_V(:,1);envelope.upper_knots_s_V(:,1)];
knots=q.ramp_start+elapsed;
tq=unique([q.ramp_start;t(t>q.ramp_start & t<q.Tstop); ...
    knots(knots>q.ramp_start & knots<q.Tstop);q.Tstop]);
lower=held_envelope(tq-q.ramp_start,envelope.lower_knots_s_V);
upper=held_envelope(tq-q.ramp_start,envelope.upper_knots_s_V);
for b=1:2
    name=sprintf('V%d',b);
    v=interp1(t,record.(name)(:),tq,'linear');
    metric.lower_margin_V(b)=min(v-lower);
    metric.upper_margin_V(b)=min(upper-v);
    earlyEnd=q.ramp_end+0.1;
    te=[q.ramp_start;t(t>q.ramp_start & t<earlyEnd);earlyEnd];
    ve=interp1(t,record.(name)(:),te,'linear');
    metric.early_longest_s(b)=longest_below(te,ve,22.4);
end
if any(metric.lower_margin_V < -envelope.comparison_roundoff_V) ...
        || any(metric.upper_margin_V < -envelope.comparison_roundoff_V)
    metric.aviation='fail';
else
    metric.aviation='pass';
end
if any(metric.early_longest_s > .005+1e-12)
    metric.early='fail';
else
    metric.early='pass';
end
if any(strcmp({metric.steady,metric.aviation,metric.early},'fail'))
    metric.status='fail';
elseif all(strcmp({metric.steady,metric.aviation,metric.early},'pass'))
    metric.status='pass';
end
end

function v=held_envelope(t,knots)
v=interp1(knots(:,1),knots(:,2),min(t,knots(end,1)),'linear');
end

function longest=longest_below(t,v,threshold)
% Piecewise-linear crossings, rather than counting low samples.
low=v<threshold;
starts=find(low & ~[false;low(1:end-1)]);
ends=find(low & ~[low(2:end);false]);
if isempty(starts),longest=0;return;end
a=t(starts);b=t(ends);
for k=1:numel(starts)
    i=starts(k);j=ends(k);
    if i>1,a(k)=t(i-1)+(t(i)-t(i-1))*(v(i-1)-threshold)/(v(i-1)-v(i));end
    if j<numel(t),b(k)=t(j)+(t(j+1)-t(j))*(threshold-v(j))/(v(j+1)-v(j));end
end
longest=max(b-a);
end
