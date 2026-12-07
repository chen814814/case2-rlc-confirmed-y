function result = dataset_execution_fingerprint(root, whichCase)
% Case 1 asset and solver identity. Output paths and worker count are excluded.
    assert(strcmp(whichCase,'case1'),'This release runs Case 1 only.');
    names={'CPL/cpl_harness.slx','development/common/CPL_Load_Lib.slx', ...
        'development/case1/models/Case1_Single_CPL_Instability.slx', ...
        'development/dataset/dataset_execution_fingerprint.m', ...
        'development/dataset/dataset_classify_warnings.m', ...
        'development/dataset/dataset_normalize_case1_currents.m', ...
        'development/dataset/run_dataset_jobs.m'};
    lines={['case1-bulk-physical-v1:' version('-release')]};
    for i=1:numel(names)
        file=fullfile(root,names{i});
        fid=fopen(file,'rb'); assert(fid>=0,'Cannot read %s',file);
        cleanup=onCleanup(@() fclose(fid)); %#ok<NASGU>
        bytes=fread(fid,inf,'*uint8');
        clear cleanup
        lines{end+1}=[names{i} ':' digest(bytes)]; %#ok<AGROW>
    end
    result=struct('sha256',digest(unicode2native(strjoin(lines,newline),'UTF-8')), ...
        'files',{names},'legacy_sha256',{{}});
end

function hex=digest(bytes)
    md=java.security.MessageDigest.getInstance('SHA-256');
    md.update(typecast(uint8(bytes(:)),'int8'));
    raw=typecast(md.digest(),'uint8');
    hex=lower(reshape(dec2hex(raw,2).',1,[]));
end
