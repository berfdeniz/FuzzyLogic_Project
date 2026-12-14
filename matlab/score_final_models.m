function score_final_models(inputFile, rulesFile, anfisFile, outDir)
% Scores of the final Mamdani system and the final ANFIS for new records (external test). Called by
% pipeline/run_external.py. The outcome is not handed over, nothing is trained and no metric is computed.
% inputFile: line, age, cp_asym, hr_pct, oldpeak, exang; rulesFile: 108 rules with out_mf; anfisFile: 50 parameters.
% Nothing is skipped or clipped: the first problem, also a MATLAB warning, stops the run (matlab_error.txt).
here = fileparts(mfilename('fullpath'));
addpath(here);
place = "reading the files";
lastwarn('');
try
    names = ["age", "cp_asym", "hr_pct", "oldpeak", "exang"];
    D = readtable(inputFile);
    assert(isequal(string(D.Properties.VariableNames), ["line", names]), 'the input file must hold the line numbers and the five inputs only');
    X = D{:, names};
    assert(height(D) > 0 && all(diff(D.line) > 0), 'lines must be strictly increasing');
    assert(all(validate_inputs(X)), 'records rejected by input validation');
    T = readtable(rulesFile, 'TextType', 'string');
    assert(height(T) == 108 && isequal(T.rule, (1:108)') && isequal(T{:, ["age_mf", "cp_mf", "hr_mf", "op_mf", "ex_mf"]}, rule_antecedents([3 2 3 3 2])), 'the rule table is not complete or has another order');
    P = readtable(anfisFile);
    assert(height(P) == 1 && isequal(string(P.Properties.VariableNames), ["epochs", compose("g%d", 1:18), compose("c%d", 1:32)]) && all(isfinite(P{1, :})), 'the ANFIS parameters are not complete');
    opt = quiet_options();
    place = "Mamdani";
    m = evalfis(build_mamdani(T.out_mf), X, opt);
    assert(numel(m) == height(D) && all(isfinite(m)) && all(m >= 0 & m <= 100), 'invalid Mamdani score');
    no_warning();
    place = "ANFIS";
    f = build_anfis("initial");
    q = 1;
    for v = [1 3 4]
        for i = 1:2
            f.Inputs(v).MembershipFunctions(i).Parameters = P{1, q + (1:3)};
            q = q + 3;
        end
    end
    for r = 1:32
        f.Outputs(1).MembershipFunctions(r).Parameters = P{1, 19 + r};
    end
    assert(isequal(anfis_constants(f), P{1, 20:51}'), 'the constants were not set');
    a = evalfis(f, X, opt);
    assert(numel(a) == height(D) && all(isfinite(a)), 'invalid ANFIS score');
    no_warning();
    place = "writing the files";
    write(outDir, "scores.csv", "model,line,score", [compose("mamdani,%d,%.17g", D.line, m); compose("anfis,%d,%.17g", D.line, a)]);
    t = ver('fuzzy');
    write(outDir, "matlab_info.csv", "item,value", ["matlab," + string(version); "fuzzy_logic_toolbox," + string(t.Version) + " " + string(t.Release); ...
        "records," + string(height(D)); "trainings,0"; "warnings,0"; "complete,yes"]);
    fprintf('complete: %d records, 2 models, no training\n', height(D));
catch e
    if isfile(fullfile(outDir, 'scores.csv'))
        delete(fullfile(outDir, 'scores.csv'));
    end
    fid = fopen(fullfile(outDir, 'matlab_error.txt'), 'w');
    fprintf(fid, 'stopped at: %s\n%s\n%s\n', place, e.identifier, e.message);
    fclose(fid);
    fprintf('STOPPED at: %s\n', place);
    rethrow(e);
end
end

function write(outDir, name, header, rows)
fid = fopen(fullfile(outDir, name), 'w');
fprintf(fid, '%s\n', header, rows);
fclose(fid);
end

function no_warning()
[text, id] = lastwarn;
assert(isempty(text) && isempty(id), 'score_final_models:warning', 'MATLAB warning: %s %s', id, text);
end
