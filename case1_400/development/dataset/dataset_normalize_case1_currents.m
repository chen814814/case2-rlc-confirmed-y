function record = dataset_normalize_case1_currents(record)
%DATASET_NORMALIZE_CASE1_CURRENTS Fixed conventions verified against measured KCL.
% Positive Isrc supplies the bus; positive Icap charges the capacitor.
% Keep raw sensor outputs. Never choose signs per trace or take abs(currents).
    record.Isrc=-record.Isrc_raw;
    record.Icap=record.Icap_raw;
end
