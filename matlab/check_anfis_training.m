function R = check_anfis_training()
% NOT YET EXECUTED. K2 and K6-K15 and K19: training behaviour on synthetic data. Nothing here selects a setting.
D = load_fixture("anfis_data");
[T, yT] = dataset(D, "test");
G = load_fixture("points");
G = G{:, ["age", "cp_asym", "hr_pct", "oldpeak", "exang"]};
fis0 = build_anfis("initial");
opt = quiet_options();
hasAnfis = exist('anfis', 'file') > 0;     % not recommended since R2026a, so it may be missing in later releases
R = table();

for name = ["n194", "n242", "n303"]
    [X, y] = dataset(D, name);
    N = firing_matrix(fis0, X);
    R = [R; result_row("K8", name + " before training: rank and condition number", "INFO", ...
        compose("rank %d of 32, condition %.3e", rank(N), cond(N)), "recorded")]; %#ok<AGROW>
    for epochs = [10 50]
        tag = name + ", " + string(epochs) + " epochs";
        [f, info] = train_anfis(fis0, X, y, epochs, "tunefis");

        % K2 tunefis against anfis
        infoA = struct('warnings', 0, 'lastWarning', "");
        if hasAnfis
            [g, infoA] = train_anfis(fis0, X, y, epochs, "anfis");
            d = max(abs(evalfis(f, T, opt) - evalfis(g, T, opt)));
            R = [R; result_row("K2", tag + ": tunefis(Method=anfis) against anfis", pass_if(d <= 1e-9), ...
                compose("max prediction difference %.2e", d), "<= 1e-9 (a difference must be explained before choosing)")]; %#ok<AGROW>
        else
            R = [R; result_row("K2", tag + ": anfis is not available in this release", "INFO", "tunefis only", "recorded")]; %#ok<AGROW>
        end

        % K6 binary functions unchanged
        same = true;
        for j = [2 5]
            for i = 1:2
                same = same && isequal(f.Inputs(j).MembershipFunctions(i).Parameters, fis0.Inputs(j).MembershipFunctions(i).Parameters);
            end
        end
        R = [R; result_row("K6", tag + ": binary-input parameters identical after training", pass_if(same), string(same), ...
            "isequal; if FAIL use F0 (K7)")]; %#ok<AGROW>
        moved = max(abs(f.Inputs(1).MembershipFunctions(1).Parameters - fis0.Inputs(1).MembershipFunctions(1).Parameters));
        R = [R; result_row("K6", tag + ": continuous-input parameters did move (control)", pass_if(moved > 0), ...
            compose("max change of the first age function %.3e", moved), "> 0")]; %#ok<AGROW>
        c = crispify_binary(f);
        d = max(abs(evalfis(c, T, opt) - evalfis(f, T, opt)));
        R = [R; result_row("K7", tag + ": F0 conversion keeps the predictions", pass_if(d <= 1e-9), compose("%.2e", d), "<= 1e-9")]; %#ok<AGROW>

        % K8 after training, K9, K10, K11
        N = firing_matrix(f, X);
        R = [R; result_row("K8", tag + " after training: rank and condition number", "INFO", ...
            compose("rank %d of 32, condition %.3e", rank(N), cond(N)), "recorded")]; %#ok<AGROW>
        R = [R; result_row("K9", tag + ": warnings during training", pass_if(info.warnings == 0 && infoA.warnings == 0), ...
            "tunefis " + string(info.warnings) + ", anfis " + string(infoA.warnings) + "; last: " + info.lastWarning + " " + infoA.lastWarning, ...
            "0; a singularity or rank warning stops the project")]; %#ok<AGROW>
        pTrain = evalfis(f, X, opt);
        pTest = evalfis(f, T, opt);
        pGrid = evalfis(f, G, opt);
        bad = sum(~isfinite([pTrain; pTest; pGrid]));
        R = [R; result_row("K10", tag + ": NaN or Inf predictions", pass_if(bad == 0), string(bad), "0")]; %#ok<AGROW>
        out = @(p) 100 * mean(p < 0 | p > 1);
        R = [R; result_row("K10", tag + ": predictions outside [0, 1]", "INFO", ...
            compose("training %.1f%%, test %.1f%%, coverage points %.1f%%", out(pTrain), out(pTest), out(pGrid)), "recorded")]; %#ok<AGROW>
        e = info.trainError(:);
        R = [R; result_row("K11", tag + ": constants, training error and step size", "INFO", ...
            compose("max |constant| %.3e; RMSE first %.6f, last %.6f, minimum %.6f at epoch %d; epochs with rising error %d; step %.4g to %.4g", ...
            max(abs(anfis_constants(f))), e(1), e(end), min(e), find(e == min(e), 1), sum(diff(e) > 0), info.stepSize(1), info.stepSize(end)), ...
            "recorded")]; %#ok<AGROW>
        R = [R; result_row("K11", tag + ": training error finite and not diverging", pass_if(all(isfinite(e)) && e(end) <= 2 * e(1)), ...
            compose("last / first = %.3f", e(end) / e(1)), "finite; last error at most twice the first")]; %#ok<AGROW>
    end
end

% K7 control: binary gbell functions do change in training, so the conversion is really exercised
[X, y] = dataset(D, "n303");
soft0 = build_anfis("binary_gbell");
soft = train_anfis(soft0, X, y, 10);
change = max(abs(soft.Inputs(2).MembershipFunctions(1).Parameters - soft0.Inputs(2).MembershipFunctions(1).Parameters));
d = max(abs(evalfis(crispify_binary(soft), T, opt) - evalfis(soft, T, opt)));
R = [R; result_row("K7", "F0 conversion with trained non-crisp binary functions", pass_if(d <= 1e-9 && change > 0), ...
    compose("max difference %.2e; binary parameter change %.2e", d, change), "<= 1e-9 and change > 0")];

% K12 starting values: a times (1 +/- 10%), c shifted by up to +/- 10% of a, 20 repeats
base = train_anfis(fis0, X, y, 10);
p0 = evalfis(base, T, opt);
rng(20261205, 'twister');
auc = zeros(20, 1);
shift = zeros(20, 1);
outside = zeros(20, 1);
for k = 1:20
    s = fis0;
    for j = [1 3 4]
        for i = 1:2
            p = s.Inputs(j).MembershipFunctions(i).Parameters;
            u = 0.1 * (2 * rand(1, 2) - 1);
            s.Inputs(j).MembershipFunctions(i).Parameters = [p(1) * (1 + u(1)), p(2), p(3) + p(1) * u(2)];
        end
    end
    p = evalfis(train_anfis(s, X, y, 10), T, opt);
    auc(k) = auc_ties(yT, p);
    shift(k) = max(abs(p - p0));
    outside(k) = 100 * mean(p < 0 | p > 1);
end
R = [R; result_row("K12", "20 perturbed starts (synthetic test set)", "INFO", ...
    compose("AUC %.4f (base) vs %.4f to %.4f; max prediction difference %.3f; outside [0,1] %.1f%% to %.1f%%", ...
    auc_ties(yT, p0), min(auc), max(auc), max(shift), min(outside), max(outside)), "recorded; sensitivity to the start")];

% K13 initial step size
for s = [0.005 0.02]
    p = evalfis(train_anfis(fis0, X, y, 10, "tunefis", s), T, opt);
    R = [R; result_row("K13", "initial step size " + string(s) + " instead of 0.01", "INFO", ...
        compose("AUC %.4f, max prediction difference %.3e", auc_ties(yT, p), max(abs(p - p0))), "recorded; not used for tuning")]; %#ok<AGROW>
end

% K14 row order, K15 repeatability
o = randperm(numel(y));
p = evalfis(train_anfis(fis0, X(o, :), y(o), 10), T, opt);
R = [R; result_row("K14", "training records in another order", "INFO", compose("max prediction difference %.2e", max(abs(p - p0))), ...
    "recorded; about 1e-9 or less is expected for batch training")];
R = [R; result_row("K15", "same input trained twice", pass_if(isequal(evalfis(train_anfis(fis0, X, y, 10), T, opt), p0)), ...
    "isequal of predictions", "identical")];

% K19 error of predictions whose exact score is known (0 or 100). The rounding rule is NOT changed here: a FAIL is
% reported and the common rule for all three models is decided by the user before any real-data evaluation.
names = ["zero194", "zero303", "one194", "one303", "mix303"];
exactScore = [0 0 100 100 0];
for k = 1:numel(names)
    S = D(D.dataset == "tietest" & D.tie_block == 1, :);
    if names(k) == "mix303"
        S = S(S.oldpeak == 0, :);          % exact score known only at oldpeak = 0
    end
    B = S{:, ["age", "cp_asym", "hr_pct", "oldpeak", "exang"]};
    [X, y] = dataset(D, names(k));
    for epochs = [10 50]
        p = 100 * evalfis(train_anfis(fis0, X, y, epochs), B, opt);
        d = max(abs(p - exactScore(k)));
        R = [R; result_row("K19", names(k) + ", " + string(epochs) + " epochs: scores whose exact value is " + string(exactScore(k)), ...
            pass_if(d < 5e-10), compose("%d records, max deviation %.2e, distinct values %d, after rounding to 9 decimals %d", ...
            numel(p), d, numel(unique(p)), numel(unique(round(p, 9) + 0))), ...
            "max deviation < 5e-10 (0-100 scale); FAIL: 9 decimals do not restore such ties, stop and report")]; %#ok<AGROW>
    end
end
end

function [X, y] = dataset(D, name)
S = D(D.dataset == name, :);
X = S{:, ["age", "cp_asym", "hr_pct", "oldpeak", "exang"]};
y = S.y;
end

function a = auc_ties(y, s)
pos = s(y == 1);
neg = s(y == 0)';
a = mean((pos > neg) + 0.5 * (pos == neg), 'all');
end
