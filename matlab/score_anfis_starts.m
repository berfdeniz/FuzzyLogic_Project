function score_anfis_starts(inputFile, foldsFile, jobsFile, outDir, purpose)
% Stage 5.7: trains the ANFIS from the frozen starting points 1 to 20 and scores the evaluation records (protocol 1.1,
% analysis D). Called by pipeline/run_package3.py. No metric is computed here.
% jobsFile: start, repeat, outer_fold, inner_fold, epochs; inner_fold 0 = training on the outer training set and scoring
%           of the outer test fold. One call holds inner jobs or outer jobs, never both; no job can be listed twice; the
%           final-model block 0/0 is refused.
% purpose:  "analysis" (default) or "test". Start 0 is the main analysis; it is trained here only for "test".
% Training, checks and raw output are those of score_inner.m and score_outer.m. Nothing is skipped or replaced: the
% first problem, also a MATLAB warning, stops the run, names start and split in matlab_error.txt and leaves no scores.
if nargin < 5
    purpose = "analysis";
end
here = fileparts(mfilename('fullpath'));
addpath(here);
place = "reading the files";
lastwarn('');
try
    names = ["age", "cp_asym", "hr_pct", "oldpeak", "exang"];
    D = readtable(inputFile, 'TextType', 'string');
    X = D{:, names};
    y = D.y;
    assert(all(diff(D.line) > 0), 'lines must be strictly increasing');
    assert(all(validate_inputs(X)), 'records rejected by input validation');
    assert(all(y == 0 | y == 1), 'y must be 0 or 1');
    F = readtable(foldsFile, 'TextType', 'string');
    J = readtable(jobsFile);
    key = ["start", "repeat", "outer_fold", "inner_fold", "epochs"];
    assert(isequal(string(J.Properties.VariableNames), key) && height(J) > 0, 'job list is empty or has other columns');
    lowest = 1 - double(string(purpose) == "test");
    assert(all(J.start >= lowest & J.start <= 20 & J.start == round(J.start)), 'only the starts 1 to 20 are trained here');
    assert(all(J.repeat > 0 & J.outer_fold > 0), 'the final-model block is not trained');
    assert(all(J.inner_fold > 0) || all(J.inner_fold == 0), 'inner and outer jobs must not be mixed');
    assert(height(unique(J(:, key(1:4)), 'rows')) == height(J), 'a job is listed twice');
    assert(all(ismember(J.epochs, [10 50])), 'unknown number of epochs');
    assert(height(unique(J(:, key([2 3 5])), 'rows')) == height(unique(J(:, key(2:3)), 'rows')), 'one block has two numbers of epochs');
    starts = unique(J.start);
    fis0 = cell(21, 1);
    used = strings(numel(starts), 1);
    for i = 1:numel(starts)
        fis0{starts(i) + 1} = build_anfis_start(starts(i));
        used(i) = starts(i) + join(compose(",%.17g", parameters(fis0{starts(i) + 1})), "");
    end
    opt = quiet_options();
    no_warning();
    splits = unique(J{:, ["repeat", "outer_fold", "inner_fold", "epochs"]}, 'rows');
    scores = cell(height(J), 1);
    models = strings(height(J), 1);
    diagnostics = strings(height(J), 1);
    n = 0;
    for b = 1:size(splits, 1)
        q = splits(b, :);
        split = sprintf("repeat %d, outer fold %d, inner fold %d", q(1:3));
        place = split;
        [trainLines, evalLines] = split_records(F, q(1), q(2), q(3));
        [okT, tr] = ismember(trainLines, D.line);
        [okE, ev] = ismember(evalLines, D.line);
        assert(~isempty(tr) && ~isempty(ev) && all(okT) && all(okE), 'split is missing or refers to records that are not in the data');
        assert(isempty(intersect(tr, ev)) && all(diff(trainLines) > 0), 'training and evaluation records overlap or are not sorted');
        if q(3) == 0
            assert(numel(tr) + numel(ev) == height(D), 'training and test records are not complete');
        end
        for k = J.start(all(J{:, ["repeat", "outer_fold", "inner_fold", "epochs"]} == q, 2))'
            place = sprintf("start %d, ", k) + split + sprintf(", %d epochs", q(4));
            no_warning();
            [f, info] = train_anfis(fis0{k + 1}, X(tr, :), y(tr), q(4));
            assert(info.warnings == 0, 'score_anfis_starts:warning', 'MATLAB warning during training: %s', info.lastWarning);
            c = anfis_constants(f);
            g = parameters(f);
            assert(all(isfinite([c; g'; info.trainError(:)])), 'training returned NaN or Inf');
            assert(isequal(binary(f), binary(fis0{k + 1})), 'a binary-input function changed during training');
            s = evalfis(f, X(ev, :), opt);
            assert(numel(s) == numel(ev) && all(isfinite(s)), 'NaN or Inf score');
            N = firing(f, X(tr, :));
            no_warning();
            n = n + 1;
            scores{n} = compose("%d,%d,%d,%d,%d,%d,%.17g", repmat([k q], numel(ev), 1), evalLines, s);
            models(n) = sprintf("%d,%d,%d,%d,%d", k, q) + join(compose(",%.17g", [g, c']), "");
            diagnostics(n) = sprintf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.17g,%.17g,%.17g,%d,%.17g,%.17g,%.17g,%d", k, q, numel(tr), numel(ev), info.warnings, ...
                sum(~isfinite(s)), sum(s < 0 | s > 1), 100 * min(s), 100 * max(s), max(abs(c)), rank(N), cond(N), info.trainError(1), info.trainError(end), numel(info.trainError));
        end
        if b == size(splits, 1) || any(splits(b + 1, 1:2) ~= q(1:2))
            fprintf('repeat %d, outer fold %d complete, %d of %d trainings\n', q(1), q(2), n, height(J));
        end
    end
    assert(n == height(J), 'not every job was run');
    place = "writing the files";
    scores = vertcat(scores{:});
    v = ver('fuzzy');
    no_warning();
    head = "start,repeat,outer_fold,inner_fold,epochs,";
    g = join(compose("g%d", 1:18), ",");
    write(outDir, "scores.csv", head + "line,score", scores);
    write(outDir, "models.csv", head + g + "," + join(compose("c%d", 1:32), ","), models);
    write(outDir, "diagnostics.csv", head + "n_train,n_eval,warnings,nonfinite_scores,scores_outside_0_100,min_score_100,max_score_100,max_abs_constant," + ...
        "rank,condition,first_training_error,last_training_error,epochs_run", diagnostics);
    write(outDir, "starts_used.csv", "start," + g, used);
    write(outDir, "matlab_info.csv", "item,value", ["matlab," + string(version); "fuzzy_logic_toolbox," + string(v.Version) + " " + string(v.Release); ...
        "trainings," + string(n); "scores," + string(numel(scores)); "warnings,0"; "complete,yes"]);
    fprintf('complete: %d trainings, %d scores, %d starts\n', n, numel(scores), numel(starts));
catch e
    for name = ["scores.csv", "models.csv", "diagnostics.csv", "matlab_info.csv"]
        if isfile(fullfile(outDir, name))
            delete(fullfile(outDir, name));
        end
    end
    fid = fopen(fullfile(outDir, 'matlab_error.txt'), 'w');
    fprintf(fid, 'stopped at: %s\n%s\n%s\n', place, e.identifier, e.message);
    fclose(fid);
    fprintf('STOPPED at: %s\n', place);
    rethrow(e);
end
end

function g = parameters(f)
% The 18 values a, b, c of the bell functions of age, hr_pct and oldpeak.
g = zeros(1, 0);
for v = [1 3 4]
    for i = 1:2
        g = [g, f.Inputs(v).MembershipFunctions(i).Parameters]; %#ok<AGROW>
    end
end
end

function p = binary(f)
p = cell(2, 2);
for v = 1:2
    for i = 1:2
        p{v, i} = f.Inputs(3 * v - 1).MembershipFunctions(i).Parameters;
    end
end
end

function write(outDir, name, header, rows)
fid = fopen(fullfile(outDir, name), 'w');
fprintf(fid, '%s\n', header, rows);
fclose(fid);
end

function no_warning()
[text, id] = lastwarn;
assert(isempty(text) && isempty(id), 'score_anfis_starts:warning', 'MATLAB warning: %s %s', id, text);
end

function N = firing(f, X)
% Normalised firing strengths (rank and condition number only; not used for any score).
rules = f.Rules;
A = vertcat(rules.Antecedent);
W = ones(size(X, 1), numel(rules));
for j = 1:size(X, 2)
    mu = zeros(size(X, 1), 2);
    for i = 1:2
        mu(:, i) = evalmf(f.Inputs(j).MembershipFunctions(i), X(:, j));
    end
    W = W .* mu(:, A(:, j));
end
N = W ./ sum(W, 2);
end
