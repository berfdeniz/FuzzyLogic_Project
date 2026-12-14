function score_grid(axesFile, tablesFile, op, outDir)
% Stage 5.7: scores of stored Mamdani rule tables on an artificial input grid (protocol 1.1, analysis B).
% Called by pipeline/run_package1.py. No patient record is read and no measure is computed here.
% axesFile:   variable, point, value (grid points of each input)
% tablesFile: table, rule, age_mf, cp_mf, hr_mf, op_mf, ex_mf, out_mf (108 rules per table)
% op:         "min" (main model) or "prod"
% scores.bin: double, little endian; one block per table in ascending table number, grid points in the order of
%             rule_antecedents (first input slowest). The first problem stops the run, is written to matlab_error.txt
%             and leaves no score file behind. A MATLAB warning is also a problem, even if its display is switched off.
here = fileparts(mfilename('fullpath'));
addpath(here);
place = "reading the files";
lastwarn('');
try
    op = string(op);
    A = readtable(axesFile, 'TextType', 'string');
    names = ["age", "cp_asym", "hr_pct", "oldpeak", "exang"];
    n = zeros(1, 5);
    values = cell(1, 5);
    for j = 1:5
        V = sortrows(A(A.variable == names(j), :), 'point');
        assert(height(V) >= 2 && isequal(V.point, (1:height(V))') && all(diff(V.value) > 0), 'grid axis is missing, incomplete or not increasing');
        values{j} = V.value;
        n(j) = height(V);
    end
    P = rule_antecedents(n);
    X = zeros(size(P));
    for j = 1:5
        X(:, j) = values{j}(P(:, j));
    end
    assert(all(validate_inputs(X)), 'grid points rejected by input validation');
    T = readtable(tablesFile);
    ids = unique(T.table);
    assert(isequal(ids, (1:numel(ids))'), 'tables must be numbered 1, 2, ...');
    antecedents = rule_antecedents([3 2 3 3 2]);
    opt = quiet_options();
    S = zeros(size(X, 1), numel(ids));
    for t = 1:numel(ids)
        place = sprintf("table %d", t);
        R = sortrows(T(T.table == t, :), 'rule');
        assert(height(R) == 108 && isequal(R{:, ["age_mf", "cp_mf", "hr_mf", "op_mf", "ex_mf"]}, antecedents), 'rule table is missing or has another rule order');
        s = evalfis(build_mamdani(R.out_mf, op), X, opt);
        assert(numel(s) == size(X, 1) && all(isfinite(s)) && all(s >= 0 & s <= 100), 'invalid Mamdani score');
        S(:, t) = s;
        no_warning();
        fprintf('%s complete\n', place);
    end
    no_warning();
    place = "writing the files";
    fid = fopen(fullfile(outDir, 'scores.bin'), 'w', 'ieee-le');
    count = fwrite(fid, S, 'double');
    fclose(fid);
    assert(count == numel(S), 'score file is not complete');
    v = ver('fuzzy');
    fid = fopen(fullfile(outDir, 'matlab_info.csv'), 'w');
    fprintf(fid, '%s\n', "item,value", "matlab," + string(version), "fuzzy_logic_toolbox," + string(v.Version) + " " + string(v.Release), ...
        "operator," + op, "tables," + string(numel(ids)), "points," + string(size(X, 1)), "warnings,0", "complete,yes");
    fclose(fid);
    fprintf('complete: %d tables, %d grid points, operator %s\n', numel(ids), size(X, 1), op);
catch e
    if isfile(fullfile(outDir, 'scores.bin'))
        delete(fullfile(outDir, 'scores.bin'));
    end
    fid = fopen(fullfile(outDir, 'matlab_error.txt'), 'w');
    fprintf(fid, 'stopped at: %s\n%s\n%s\n', place, e.identifier, e.message);
    fclose(fid);
    fprintf('STOPPED at: %s\n', place);
    rethrow(e);
end
end

function no_warning()
[text, id] = lastwarn;
assert(isempty(text) && isempty(id), 'score_grid:warning', 'MATLAB warning: %s %s', id, text);
end
