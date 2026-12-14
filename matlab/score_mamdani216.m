function score_mamdani216(inputFile, rulesFile, foldsFile, jobsFile, outDir)
% Stage 5.7: scores of the Mamdani system with four chest pain categories and 216 rules (protocol 1.1, analysis G).
% Called by pipeline/run_package5.py. The class labels are not handed over and no metric is computed here. Apart from the
% second input and the number of rules this is score_mamdani.m with the operator min.
% inputFile: line, age, cp (1 to 4), hr_pct, oldpeak, exang
% jobsFile:  repeat, outer_fold, inner_fold, m; every job scores the evaluation records of one split with the stored
%            rule table of its training set. inner_fold 0 = outer test fold. One call holds inner jobs or outer jobs,
%            never both; an outer test fold can be listed only once; the final-model block 0/0 is refused.
% Nothing is skipped: the first problem, also a MATLAB warning, stops the run and is written to matlab_error.txt.
here = fileparts(mfilename('fullpath'));
addpath(here);
place = "reading the files";
lastwarn('');
try
    names = ["age", "cp", "hr_pct", "oldpeak", "exang"];
    D = readtable(inputFile);
    assert(isequal(string(D.Properties.VariableNames), ["line", names]), 'the input file must hold the line numbers and the five inputs only');
    X = D{:, names};
    assert(all(diff(D.line) > 0), 'lines must be strictly increasing');
    assert(all(ismember(X(:, 2), 1:4)) && all(validate_inputs([X(:, 1), double(X(:, 2) == 4), X(:, 3:5)])), 'records rejected by input validation');
    F = readtable(foldsFile, 'TextType', 'string');
    R = readtable(rulesFile, 'TextType', 'string');
    J = readtable(jobsFile);
    key = ["repeat", "outer_fold", "inner_fold", "m"];
    assert(isequal(string(J.Properties.VariableNames), key) && height(J) > 0, 'job list is empty or has other columns');
    assert(all(J.repeat > 0 & J.outer_fold > 0), 'the final-model block is not scored');
    assert(all(J.inner_fold > 0) || all(J.inner_fold == 0), 'inner and outer jobs must not be mixed');
    assert(height(unique(J, 'rows')) == height(J), 'a job is listed twice');
    if all(J.inner_fold == 0)
        assert(height(unique(J(:, key(1:2)), 'rows')) == height(J), 'an outer test fold is listed twice');
    end
    ruleKey = R{:, key};
    antecedents = rule_antecedents([3 4 3 3 2]);
    opt = quiet_options();
    no_warning();
    rows = cell(height(J), 1);
    for i = 1:height(J)
        q = J{i, key};
        place = sprintf("repeat %d, outer fold %d, inner fold %d, m %g", q);
        [trainLines, evalLines] = split_records(F, q(1), q(2), q(3));
        [found, ev] = ismember(evalLines, D.line);
        assert(~isempty(trainLines) && ~isempty(ev) && all(found) && all(ismember(trainLines, D.line)), 'split is missing or refers to records that are not in the data');
        assert(isempty(intersect(trainLines, evalLines)), 'training and evaluation records overlap');
        T = sortrows(R(all(ruleKey == q, 2), :), 'rule');
        assert(height(T) == 216 && isequal(T{:, ["age_mf", "cp_mf", "hr_mf", "op_mf", "ex_mf"]}, antecedents), 'rule table is missing or has another rule order');
        assert(all(T.n_train == numel(trainLines)), 'rule table belongs to another training set');
        s = evalfis(build_mamdani216(T.out_mf), X(ev, :), opt);
        assert(numel(s) == numel(ev) && all(isfinite(s)) && all(s >= 0 & s <= 100), 'invalid Mamdani score');
        no_warning();
        rows{i} = compose("%d,%d,%d,mamdani,%g,%d,%.17g", repmat(q, numel(ev), 1), evalLines, s);
    end
    rows = vertcat(rows{:});
    place = "writing the files";
    write(outDir, "scores.csv", "repeat,outer_fold,inner_fold,model,candidate,line,score", rows);
    v = ver('fuzzy');
    no_warning();
    write(outDir, "matlab_info.csv", "item,value", ["matlab," + string(version); "fuzzy_logic_toolbox," + string(v.Version) + " " + string(v.Release); ...
        "rules,216"; "jobs," + string(height(J)); "scores," + string(numel(rows)); "warnings,0"; "complete,yes"]);
    fprintf('complete: %d jobs, %d scores, 216 rules\n', height(J), numel(rows));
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
assert(isempty(text) && isempty(id), 'score_mamdani216:warning', 'MATLAB warning: %s %s', id, text);
end
