function C = k19_impact(rawFile)
% Stage 5.3 extra analysis: how much does the K19 deviation matter? Synthetic data only. Descriptive: there is no
% acceptance limit here, and the K19 result (6 FAIL) and its limit are not changed.
% MATLAB score:    100 * evalfis of the system trained by tunefis(Method="anfis"), unchanged.
% Expected score:  100 * exact least-squares prediction for the membership functions that MATLAB returned. It is used
%                  for comparison only and is never written into a fuzzy system.
% Scores are rounded to 9 decimals before AUC and threshold, as in pipeline/metrics.py. rawFile: unrounded scores
% for the independent check in Python.
here = fileparts(mfilename('fullpath'));
addpath(here);
out = fullfile(here, 'results');
D = load_fixture("anfis_data");
fis0 = build_anfis("initial");
opt = quiet_options();
[T, yT] = dataset(D, "test");        % AUC and classes
[S, yS] = dataset(D, "tietest");     % threshold selection; also holds the K19 records
C = table();

% ---- checks of this analysis itself
[X, y] = dataset(D, "n194");
f = train_anfis(fis0, X, y, 10);
C = [C; result_row("A1", "vectorised firing strengths equal evalfis", pass_if(max(abs(firing(f, T) - firing_matrix(f, T)), [], 'all') <= 1e-12), ...
    compose("%.2e", max(abs(firing(f, T) - firing_matrix(f, T)), [], 'all')), "<= 1e-12")];
C = [C; result_row("A2", "firing strengths times MATLAB constants equal evalfis", pass_if(max(abs(firing(f, T) * anfis_constants(f) - evalfis(f, T, opt))) <= 1e-12), ...
    compose("%.2e", max(abs(firing(f, T) * anfis_constants(f) - evalfis(f, T, opt)))), "<= 1e-12")];

% ---- part 1: the data sets of check_anfis_training
names = ["n194", "n242", "n303", "zero194", "zero303", "one194", "one303", "mix303"];
exactScore = [NaN NaN NaN 0 0 100 100 0];
P1 = table();
grid = -9:0.25:-3;
L = table();
for k = 1:numel(names)
    [X, y] = dataset(D, names(k));
    for epochs = [10 50]
        f = train_anfis(fis0, X, y, epochs);
        q = reference(f, X, y);
        m = [scores(f, S, q); scores(f, T, q)];
        mS = m(1:numel(yS), :);
        mT = m(numel(yS) + 1:end, :);
        r = compare(yS, mS, yT, mT);
        r = addvars(r, names(k), epochs, 'Before', 1, 'NewVariableNames', {'train', 'epochs'});
        r.rank = q.rank;
        r.cond = q.cond;
        r.max_abs_const_matlab = max(abs(q.thM));
        r.max_abs_const_expected = max(abs(q.thE));
        r.norm_ratio = norm(q.thM) / norm(q.thE);
        r.const_gap_to_shrunk = max(abs(q.thM - q.thR));
        r.score_gap_to_shrunk = max(abs(mT(:, 1) - mT(:, 3)));
        b = S(:, 2) == 0 & S(:, 5) == 1 & (names(k) ~= "mix303" | S(:, 4) == 0);
        r.k19_dev_matlab = NaN;
        r.k19_dev_expected = NaN;
        if ~isnan(exactScore(k))
            r.k19_dev_matlab = max(abs(mS(b, 1) - exactScore(k)));
            r.k19_dev_expected = max(abs(mS(b, 2) - exactScore(k)));
        end
        P1 = [P1; r]; %#ok<AGROW>
        % which shrinkage strength reproduces the MATLAB scores best?
        N = firing(f, X);
        M = firing(f, T);
        g = zeros(size(grid));
        for i = 1:numel(grid)
            g(i) = max(abs(mT(:, 1) - 100 * M * shrunk(N, y, 10 ^ grid(i))));
        end
        [gBest, i] = min(g);
        L = [L; table(names(k), epochs, 10 ^ grid(i), gBest, g(grid == -7), g(grid == -6), g(grid == -5), r.max_diff, 'VariableNames', ...
            {'train', 'epochs', 'best_lambda', 'gap_best', 'gap_1e7', 'gap_1e6', 'gap_1e5', 'gap_no_shrinkage'})]; %#ok<AGROW>
    end
end
writetable(P1, fullfile(out, 'k19_impact_sets.csv'));
writetable(L, fullfile(out, 'k19_impact_shrinkage.csv'));
C = [C; result_row("A3", "expected scores reproduce the known K19 values 0 and 100", pass_if(max(P1.k19_dev_expected) < 5e-10), ...
    compose("%.2e", max(P1.k19_dev_expected)), "< 5e-10, so the deviation belongs to the MATLAB solution")];
C = [C; result_row("A4", "K19 deviations of the MATLAB model (unchanged result: FAIL)", "INFO", ...
    join(compose("%.2e", P1.k19_dev_matlab(~isnan(P1.k19_dev_matlab)))', ", "), "as in checks.csv")];

% ---- part 2: starting-value sensitivity, same perturbations and random stream as K12-K14
[X, y] = dataset(D, "n303");
base = train_anfis(fis0, X, y, 10);
qb = reference(base, X, y);
bS = scores(base, S, qb);
bT = scores(base, T, qb);
[thrB, ~] = youden(yS, r9(bS(:, 1)));
[thrBE, ~] = youden(yS, r9(bS(:, 2)));
rng(20261205, 'twister');
P2 = table();
allM = zeros(numel(yT), 20);
allE = zeros(numel(yT), 20);
for k = 1:24
    step = 0.01;
    order = (1:numel(y))';
    s = fis0;
    if k <= 20
        label = "start " + string(k);
        for j = [1 3 4]
            for i = 1:2
                p = s.Inputs(j).MembershipFunctions(i).Parameters;
                u = 0.1 * (2 * rand(1, 2) - 1);
                s.Inputs(j).MembershipFunctions(i).Parameters = [p(1) * (1 + u(1)), p(2), p(3) + p(1) * u(2)];
            end
        end
    elseif k <= 22
        step = 0.005 * 4 ^ (k - 21);
        label = "step " + string(step);
    elseif k == 23
        order = randperm(numel(y))';
        label = "row order";
    else
        label = "base again";
    end
    f = train_anfis(s, X(order, :), y(order), 10, "tunefis", step);
    q = reference(f, X(order, :), y(order));
    mS = scores(f, S, q);
    mT = scores(f, T, q);
    [thr, ~] = youden(yS, r9(mS(:, 1)));
    [thrE, ~] = youden(yS, r9(mS(:, 2)));
    d = abs(mT(:, 1) - bT(:, 1));
    dE = abs(mT(:, 2) - bT(:, 2));
    [dMax, where] = max(d);
    P2 = [P2; table(label, auc_ties(yT, r9(mT(:, 1))), auc_ties(yT, r9(mT(:, 2))), thr, thrE, median(d), pct(d, 95), dMax, where, ...
        sum((r9(mT(:, 1)) >= thrB) ~= (r9(bT(:, 1)) >= thrB)), sum((r9(mT(:, 1)) >= thr) ~= (r9(bT(:, 1)) >= thrB)), ...
        median(dE), pct(dE, 95), max(dE), sum((r9(mT(:, 2)) >= thrBE) ~= (r9(bT(:, 2)) >= thrBE)), max(abs(mT(:, 1) - mT(:, 2))), ...
        'VariableNames', {'change', 'auc_matlab', 'auc_expected', 'threshold_matlab', 'threshold_expected', 'median_diff', ...
        'p95_diff', 'max_diff', 'record_of_max', 'classes_changed_base_threshold', 'classes_changed_own_threshold', ...
        'median_diff_expected', 'p95_diff_expected', 'max_diff_expected', 'classes_changed_expected', 'max_matlab_minus_expected'})]; %#ok<AGROW>
    if k <= 20
        allM(:, k) = mT(:, 1);
        allE(:, k) = mT(:, 2);
    end
end
writetable(P2, fullfile(out, 'k19_impact_starts.csv'));
trainBlock = 2 * X(:, 2) + X(:, 5);
testBlock = 2 * T(:, 2) + T(:, 5);
Rec = array2table([(1:numel(yT))', T, yT, bT(:, 1:2), min(allM, [], 2), max(allM, [], 2), max(allM, [], 2) - min(allM, [], 2), ...
    max(allE, [], 2) - min(allE, [], 2), mean((r9(allM) >= thrB) ~= (r9(bT(:, 1)) >= thrB), 2), sum(testBlock == trainBlock', 2)], ...
    'VariableNames', {'record', 'age', 'cp_asym', 'hr_pct', 'oldpeak', 'exang', 'y', 'base_matlab', 'base_expected', 'min_over_starts', ...
    'max_over_starts', 'range_matlab', 'range_expected', 'share_of_starts_with_other_class', 'training_records_same_binary_block'});
Rec.base_threshold = repmat(thrB, height(Rec), 1);
writetable(Rec, fullfile(out, 'k19_impact_start_records.csv'));
a = P2.auc_matlab(1:20);
ok = compose("AUC %.4f (base) vs %.4f to %.4f; max prediction difference %.3f", auc_ties(yT, r9(bT(:, 1))), min(a), max(a), max(P2.max_diff(1:20)) / 100);
K = readtable(fullfile(out, 'checks.csv'), 'TextType', 'string');
C = [C; result_row("A5", "K12 result reproduced", pass_if(startsWith(K.value(K.id == "K12"), ok)), ok, "same text as in checks.csv")];

% ---- part 3: tests of the explanation "constants are pulled towards zero"
P3 = table();
for name = ["n194", "n242", "n303", "one194", "one303"]
    [X, y] = dataset(D, name);
    f1 = train_anfis(fis0, X, y, 10);
    f2 = train_anfis(fis0, X, 1 - y, 10);
    q1 = reference(f1, X, y);
    q2 = reference(f2, X, 1 - y);
    a = scores(f1, T, q1);
    b = scores(f2, T, q2);
    s = fis0;
    u = fis0;
    for i = 1:32
        s.Outputs(1).MembershipFunctions(i).Parameters = 0;
        u.Outputs(1).MembershipFunctions(i).Parameters = 0.5;
    end
    d = max(abs(evalfis(train_anfis(s, X, y, 10), T, opt) - evalfis(train_anfis(u, X, y, 10), T, opt)));
    v = a + b - 100;
    [~, i] = max(abs(v(:, 1)));
    P3 = [P3; table(name, v(i, 1), v(i, 3), max(abs(v(:, 2))), max(abs(v(:, 1) - v(:, 3))), 100 * d, 'VariableNames', {'train', ...
        'largest_sum_minus_100_matlab', 'same_record_shrinkage_formula', 'max_abs_sum_minus_100_expected', 'max_gap_matlab_formula', 'effect_of_starting_constants'})]; %#ok<AGROW>
end
writetable(P3, fullfile(out, 'k19_impact_label_swap.csv'));

% ---- part 4: simulated nested CV on the saved fold plan (identifiers only) with synthetic records
F = readtable(fullfile(here, '..', 'data', 'splits', 'cleveland_nested_cv_folds.csv'), 'TextType', 'string');
G = load_fixture("k19_impact_data");
fid = fopen(rawFile, 'w');
fprintf(fid, 'seed,kind,epochs,repeat,outer_fold,inner_fold,line,y,matlab,expected\n');
B = unique(F(:, {'repeat', 'outer_fold'}), 'rows');
B = B(~(B.repeat == 0 & B.outer_fold == 0), :);
P4 = table();
Q4 = table();
t0 = tic;
for seed = unique(G.seed)'
    for kind = ["normal", "one"]
        H = sortrows(G(G.seed == seed & G.kind == kind, :), 'line');
        XH = H{:, ["age", "cp_asym", "hr_pct", "oldpeak", "exang"]};
        for epochs = [10 50]
            for b = 1:height(B)
                inner = unique(F.inner_fold(F.repeat == B.repeat(b) & F.outer_fold == B.outer_fold(b) & F.set == "train"))';
                yI = [];
                mI = [];
                foldAuc = [];
                for j = [inner 0]
                    [tr, ev] = split_records(F, B.repeat(b), B.outer_fold(b), j);
                    assert(isequal(H.line(tr), tr) && isequal(H.line(ev), ev));
                    f = train_anfis(fis0, XH(tr, :), H.y(tr), epochs);
                    q = reference(f, XH(tr, :), H.y(tr));
                    m = scores(f, XH(ev, :), q);
                    head = sprintf('%d,%s,%d,%d,%d,%d', seed, kind, epochs, B.repeat(b), B.outer_fold(b), j);
                    for i = 1:numel(ev)
                        fprintf(fid, '%s,%d,%d,%.17g,%.17g\n', head, ev(i), H.y(ev(i)), m(i, 1), m(i, 2));
                    end
                    Q4 = [Q4; cell2table({seed, kind, epochs, B.repeat(b), B.outer_fold(b), j, q.rank, q.cond, max(abs(q.thM)), max(abs(q.thE)), norm(q.thM) / norm(q.thE), ...
                        max(abs(m(:, 1) - m(:, 2))), max(abs(m(:, 1) - m(:, 3))), ambiguous(m(:, 1)), ambiguous(m(:, 2))})]; %#ok<AGROW>
                    if j > 0
                        yI = [yI; H.y(ev)]; %#ok<AGROW>
                        mI = [mI; m]; %#ok<AGROW>
                        foldAuc = [foldAuc; auc_ties(H.y(ev), r9(m(:, 1))), auc_ties(H.y(ev), r9(m(:, 2)))]; %#ok<AGROW>
                    else
                        r = compare(yI, mI, H.y(ev), m);
                        r = addvars(r, seed, kind, epochs, B.repeat(b), B.outer_fold(b), 'Before', 1, 'NewVariableNames', {'seed', 'kind', 'epochs', 'repeat', 'outer_fold'});
                        r.inner_auc_matlab = mean(foldAuc(:, 1));
                        r.inner_auc_expected = mean(foldAuc(:, 2));
                        P4 = [P4; r]; %#ok<AGROW>
                    end
                end
            end
            fprintf('seed %d %s %d epochs done, %.0f s\n', seed, kind, epochs, toc(t0));
        end
    end
end
fclose(fid);
Q4.Properties.VariableNames = {'seed', 'kind', 'epochs', 'repeat', 'outer_fold', 'inner_fold', 'rank', 'cond', 'max_abs_const_matlab', ...
    'max_abs_const_expected', 'norm_ratio', 'max_diff', 'score_gap_to_shrunk', 'ambiguous_gaps_matlab', 'ambiguous_gaps_expected'};
writetable(P4, fullfile(out, 'k19_impact_nested.csv'));
writetable(Q4, fullfile(out, 'k19_impact_nested_splits.csv'));
writetable(C, fullfile(out, 'k19_impact_checks.csv'));
disp(C);
end

function r = compare(yS, mS, yT, mT)
% Threshold from (yS, mS); AUC and classes on (yT, mT). Columns of m: MATLAB, expected, shrinkage formula (not rounded).
[tM, ~] = youden(yS, r9(mS(:, 1)));
[tE, ~] = youden(yS, r9(mS(:, 2)));
a = r9(mT(:, 1));
e = r9(mT(:, 2));
d = abs(mT(:, 1) - mT(:, 2));
acc = @(s, t) mean((s >= t) == (yT == 1));
r = table(numel(yT), auc_ties(yT, a), auc_ties(yT, e), tM, tE, sum((a >= tM) ~= (e >= tM)), sum((a >= tE) ~= (e >= tE)), ...
    sum((a >= tM) ~= (e >= tE)), acc(a, tM), acc(e, tE), median(d), pct(d, 95), max(d), 'VariableNames', {'n_test', 'auc_matlab', ...
    'auc_expected', 'threshold_matlab', 'threshold_expected', 'changed_at_matlab_threshold', 'changed_at_expected_threshold', ...
    'changed_at_own_thresholds', 'accuracy_matlab', 'accuracy_expected', 'median_diff', 'p95_diff', 'max_diff'});
end

function q = reference(f, X, y)
% Exact least squares (minimum norm if the rank is below 32) and the shrinkage formula, for the returned functions.
N = firing(f, X);
[U, E, V] = svd(N, 'econ');
s = diag(E);
k = s > max(size(N)) * eps(max(s));
q.rank = sum(k);
q.cond = s(1) / s(end);
q.thM = anfis_constants(f);
q.thE = V(:, k) * ((U(:, k)' * y) ./ s(k));
q.thR = shrunk(N, y, 1e-6);
end

function th = shrunk(N, y, lambda)
% Minimiser of |N th - y|^2 + lambda |th|^2. Recursive least squares started from (1/lambda) I gives the same result.
n = size(N, 2);
th = [N; sqrt(lambda) * eye(n)] \ [y; zeros(n, 1)];
end

function m = scores(f, X, q)
N = firing(f, X);
m = 100 * [evalfis(f, X, quiet_options()), N * q.thE, N * q.thR];
end

function N = firing(f, X)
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

function s = r9(s)
s = round(s, 9) + 0;
end

function n = ambiguous(s)
% Neighbouring scores closer than 1e-8 that stay different after rounding (this stops the Python pipeline).
u = unique(s);
n = sum(diff(u) < 1e-8 & diff(round(u, 9)) ~= 0);
end

function [t, J] = youden(y, s)
% Same rule as pipeline/selection.py: positive if score >= t, lowest threshold among ties.
u = unique(s)';
v = mean(s(y == 1) >= u, 1) + mean(s(y == 0) < u, 1) - 1;
i = find(v >= max(v) - 1e-12, 1);
t = u(i);
J = v(i);
end

function a = auc_ties(y, s)
a = mean((s(y == 1) > s(y == 0)') + 0.5 * (s(y == 1) == s(y == 0)'), 'all');
end

function p = pct(x, q)
% Linear interpolation between order statistics (as numpy.percentile).
x = sort(x);
h = 1 + (numel(x) - 1) * q / 100;
p = x(floor(h)) + (h - floor(h)) * (x(ceil(h)) - x(floor(h)));
end

function [X, y] = dataset(D, name)
S = D(D.dataset == name, :);
X = S{:, ["age", "cp_asym", "hr_pct", "oldpeak", "exang"]};
y = S.y;
end
