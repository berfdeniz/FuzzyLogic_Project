function score_inner(inputFile, rulesFile, foldsFile, outDir)
% Stage 5.5: inner-validation scores of the Mamdani system and the ANFIS for both candidates of each model.
% Called by pipeline/run_inner.py. Only inner folds are scored; this function has no code for outer test folds and
% computes no performance metric. Nothing is skipped: the first problem stops the run and is written to
% matlab_error.txt, and no score file is left behind. Files are written only when every split is complete.
here = fileparts(mfilename('fullpath'));
addpath(here);
place = "reading the files";
try
    D = readtable(inputFile, 'TextType', 'string');
    X = D{:, ["age", "cp_asym", "hr_pct", "oldpeak", "exang"]};
    y = D.y;
    assert(all(diff(D.line) > 0), 'lines must be strictly increasing');
    assert(all(validate_inputs(X)), 'records rejected by input validation');
    assert(all(y == 0 | y == 1), 'y must be 0 or 1');
    F = readtable(foldsFile, 'TextType', 'string');
    R = readtable(rulesFile, 'TextType', 'string');
    ruleKey = [R.repeat, R.outer_fold, R.inner_fold, R.m];
    antecedents = rule_antecedents([3 2 3 3 2]);
    opt = quiet_options();
    fis0 = build_anfis("initial");
    blocks = unique(F{:, ["repeat", "outer_fold"]}, 'rows');
    mamdani = strings(0, 1);
    anfisScores = strings(0, 1);
    models = strings(0, 1);
    diagnostics = strings(0, 1);
    for b = 1:size(blocks, 1)
        r = blocks(b, 1);
        k = blocks(b, 2);
        for j = 1:5
            place = sprintf("repeat %d, outer fold %d, inner fold %d", r, k, j);
            [trainLines, evalLines] = split_records(F, r, k, j);
            [okT, tr] = ismember(trainLines, D.line);
            [okE, ev] = ismember(evalLines, D.line);
            assert(all(okT) && all(okE) && ~isempty(tr) && ~isempty(ev), 'split refers to records that are not in the data');
            assert(isempty(intersect(tr, ev)) && all(diff(trainLines) > 0), 'training and validation records overlap or are not sorted');
            for m = [0.5 2]
                T = sortrows(R(all(ruleKey == [r k j m], 2), :), 'rule');
                assert(height(T) == 108 && isequal(T{:, ["age_mf", "cp_mf", "hr_mf", "op_mf", "ex_mf"]}, antecedents), 'rule table is missing or has another rule order');
                assert(all(T.n_train == numel(tr)), 'rule table belongs to another training set');
                s = evalfis(build_mamdani(T.out_mf), X(ev, :), opt);
                assert(all(isfinite(s)) && all(s >= 0 & s <= 100), 'invalid Mamdani score');
                mamdani = [mamdani; compose("%d,%d,%d,mamdani,%g,%d,%.17g", repmat([r k j m], numel(ev), 1), evalLines, s)]; %#ok<AGROW>
            end
            for epochs = [10 50]
                where = place + sprintf(", ANFIS %d epochs", epochs);
                [f, info] = train_anfis(fis0, X(tr, :), y(tr), epochs);
                assert(info.warnings == 0, 'score_inner:warning', '%s: MATLAB warning during training: %s', where, info.lastWarning);
                c = anfis_constants(f);
                g = zeros(1, 18);
                q = 0;
                same = true;
                for v = 1:5
                    for i = 1:2
                        p = f.Inputs(v).MembershipFunctions(i).Parameters;
                        if ismember(v, [2 5])
                            same = same && isequal(p, fis0.Inputs(v).MembershipFunctions(i).Parameters);
                        else
                            g(q + (1:3)) = p;
                            q = q + 3;
                        end
                    end
                end
                assert(all(isfinite([c; g'; info.trainError(:)])), 'score_inner:failed', '%s: training returned NaN or Inf', where);
                assert(same, 'score_inner:binary', '%s: a binary-input function changed during training', where);
                s = evalfis(f, X(ev, :), opt);
                assert(all(isfinite(s)), 'score_inner:output', '%s: NaN or Inf score', where);
                N = firing(f, X(tr, :));
                anfisScores = [anfisScores; compose("%d,%d,%d,anfis,%d,%d,%.17g", repmat([r k j epochs], numel(ev), 1), evalLines, s)]; %#ok<AGROW>
                models = [models; sprintf("%d,%d,%d,%d", r, k, j, epochs) + join(compose(",%.17g", [g, c']), "")]; %#ok<AGROW>
                diagnostics = [diagnostics; sprintf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%.17g,%.17g,%.17g,%d,%.17g,%.17g,%.17g,%d", r, k, j, epochs, numel(tr), numel(ev), ...
                    info.warnings, sum(~isfinite(s)), sum(s < 0 | s > 1), 100 * min(s), 100 * max(s), max(abs(c)), rank(N), cond(N), ...
                    info.trainError(1), info.trainError(end), numel(info.trainError))]; %#ok<AGROW>
            end
        end
        fprintf('block repeat %d, outer fold %d: inner folds complete\n', r, k);
    end
    place = "writing the files";
    scoreHeader = "repeat,outer_fold,inner_fold,model,candidate,line,score";
    parameters = join([compose("g%d", 1:18), compose("c%d", 1:32)], ",");
    write(outDir, "mamdani_inner.csv", scoreHeader, mamdani);
    write(outDir, "anfis_inner.csv", scoreHeader, anfisScores);
    write(outDir, "anfis_inner_models.csv", "repeat,outer_fold,inner_fold,epochs," + parameters, models);
    write(outDir, "anfis_inner_diagnostics.csv", "repeat,outer_fold,inner_fold,epochs,n_train,n_eval,warnings,nonfinite_scores,scores_outside_0_100," + ...
        "min_score_100,max_score_100,max_abs_constant,rank,condition,first_training_error,last_training_error,epochs_run", diagnostics);
    t = ver('fuzzy');
    write(outDir, "matlab_info.csv", "item,value", ["matlab," + string(version); "fuzzy_logic_toolbox," + string(t.Version) + " " + string(t.Release); ...
        "anfis_trainings," + string(numel(models)); "complete,yes"]);
    fprintf('complete: %d Mamdani scores, %d ANFIS scores, %d trainings\n', numel(mamdani), numel(anfisScores), numel(models));
catch e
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
