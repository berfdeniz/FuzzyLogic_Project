function train_final_anfis(inputFile, epochs, outDir)
% Final ANFIS: one training on all records of the input file (303 Cleveland records in the real run) from the frozen
% starting point 0 with the number of epochs locked in step 5.5. Called by pipeline/run_final_models.py.
% inputFile: line, age, cp_asym, hr_pct, oldpeak, exang, y
% Writes the 50 parameters, diagnostics, the training scores (only for the comparison with Python; not a result) and a
% .fis file for the Fuzzy Logic Designer. The first problem, also a MATLAB warning, stops the run (matlab_error.txt).
here = fileparts(mfilename('fullpath'));
addpath(here);
place = "reading the files";
lastwarn('');
try
    names = ["age", "cp_asym", "hr_pct", "oldpeak", "exang"];
    D = readtable(inputFile);
    assert(isequal(string(D.Properties.VariableNames), ["line", names, "y"]), 'the input file has other columns');
    X = D{:, names};
    assert(all(diff(D.line) > 0) && all(validate_inputs(X)) && all(D.y == 0 | D.y == 1), 'records rejected');
    assert(isscalar(epochs) && ismember(epochs, [10 50]), 'unknown number of epochs');
    place = "training";
    fis0 = build_anfis_start(0);
    no_warning();
    [f, info] = train_anfis(fis0, X, D.y, epochs);
    assert(info.warnings == 0, 'train_final_anfis:warning', 'MATLAB warning during training: %s', info.lastWarning);
    no_warning();
    c = anfis_constants(f);
    g = zeros(1, 18);
    q = 0;
    for v = 1:5
        for i = 1:2
            p = f.Inputs(v).MembershipFunctions(i).Parameters;
            if ismember(v, [2 5])
                assert(isequal(p, fis0.Inputs(v).MembershipFunctions(i).Parameters), 'a binary-input function changed during training');
            else
                g(q + (1:3)) = p;
                q = q + 3;
            end
        end
    end
    assert(all(isfinite([c; g'; info.trainError(:)])) && numel(info.trainError) == epochs, 'training returned NaN or Inf or stopped early');
    s = evalfis(f, X, quiet_options());
    assert(all(isfinite(s)), 'NaN or Inf score');
    place = "writing the files";
    f.Name = "heart_risk_anfis_final";
    writeFIS(f, fullfile(outDir, 'heart_risk_anfis_final.fis'));
    back = evalfis(readfis(fullfile(outDir, 'heart_risk_anfis_final.fis')), X, quiet_options());
    no_warning();
    write(outDir, "anfis_parameters.csv", "epochs," + join([compose("g%d", 1:18), compose("c%d", 1:32)], ","), sprintf("%d", epochs) + join(compose(",%.17g", [g, c']), ""));
    write(outDir, "anfis_training_scores.csv", "line,score", compose("%d,%.17g", D.line, s));
    t = ver('fuzzy');
    write(outDir, "matlab_info.csv", "item,value", ["matlab," + string(version); "fuzzy_logic_toolbox," + string(t.Version) + " " + string(t.Release); ...
        "records," + string(height(D)); "epochs_run," + string(numel(info.trainError)); compose("first_training_error,%.17g", info.trainError(1)); ...
        compose("last_training_error,%.17g", info.trainError(end)); compose("max_abs_constant,%.17g", max(abs(c))); ...
        compose("largest_difference_fis_file,%.17g", 100 * max(abs(back - s))); "warnings,0"; "complete,yes"]);
    fprintf('complete: 1 training on %d records, %d epochs\n', height(D), epochs);
catch e
    stop(outDir, place, e, "anfis_parameters.csv");
end
end

function stop(outDir, place, e, file)
if isfile(fullfile(outDir, file))
    delete(fullfile(outDir, file));
end
fid = fopen(fullfile(outDir, 'matlab_error.txt'), 'w');
fprintf(fid, 'stopped at: %s\n%s\n%s\n', place, e.identifier, e.message);
fclose(fid);
fprintf('STOPPED at: %s\n', place);
rethrow(e);
end

function write(outDir, name, header, rows)
fid = fopen(fullfile(outDir, name), 'w');
fprintf(fid, '%s\n', header, rows);
fclose(fid);
end

function no_warning()
[text, id] = lastwarn;
assert(isempty(text) && isempty(id), 'train_final_anfis:warning', 'MATLAB warning: %s %s', id, text);
end
