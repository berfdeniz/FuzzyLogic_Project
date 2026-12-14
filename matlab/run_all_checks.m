function R = run_all_checks()
% NOT YET EXECUTED. Stage 5.3 entry point: runs every check on synthetic fixtures and writes results/checks.csv.
% No patient record is read. The run stops after the first group with a FAIL (an error or a warning caught by K9
% is also a FAIL). Finished results are kept in checks.csv, later groups are listed as not run.
here = fileparts(mfilename('fullpath'));
addpath(here);
out = fullfile(here, 'results');
if ~isfolder(out)
    mkdir(out);
end
checks = {@check_environment, @check_splits, @check_inputs, @check_mamdani, @check_anfis_setup, ...
    @check_anfis_equivalence, @check_anfis_training};
R = table();
for k = 1:numel(checks)
    name = string(func2str(checks{k}));
    fprintf('%s ...\n', name);
    try
        rows = checks{k}();
    catch e
        rows = result_row(name, "stopped with an error", "FAIL", e.message, "no error");
        fprintf('%s\n', getReport(e, 'extended', 'hyperlinks', 'off'));
    end
    R = [R; rows]; %#ok<AGROW>
    if any(rows.status == "FAIL")
        for j = k + 1:numel(checks)
            R = [R; result_row(string(func2str(checks{j})), "whole group", "NOT RUN", "stopped after " + name, "")]; %#ok<AGROW>
        end
        writetable(R, fullfile(out, 'checks.csv'));
        fprintf('STOPPED: %s has a FAIL. Report it before continuing.\n', name);
        break
    end
    writetable(R, fullfile(out, 'checks.csv'));
end
disp(R(:, {'id', 'item', 'status', 'value'}));
fprintf('PASS %d, FAIL %d, INFO %d, MANUAL %d, groups not run %d\n', sum(R.status == "PASS"), sum(R.status == "FAIL"), ...
    sum(R.status == "INFO"), sum(R.status == "MANUAL"), sum(R.status == "NOT RUN"));
end
