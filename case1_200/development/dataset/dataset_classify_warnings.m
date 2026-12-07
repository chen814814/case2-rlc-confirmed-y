function [blocking,reviewed,basis] = dataset_classify_warnings(warnings,~)
% Preserve Case 1 diagnostics and keep unknown and numerical warnings blocking.
    reviewed=false(1,numel(warnings));
    basis=repmat({''},1,numel(warnings));
    for k=1:numel(warnings)
        if strcmp(warnings(k).identifier,'MATLAB:class:DynPropDuplicatesMethod') ...
                && contains(warnings(k).message,'display')
            reviewed(k)=true;
            basis{k}='display_compatibility';
        end
    end
    blocking=any(~reviewed);
end
