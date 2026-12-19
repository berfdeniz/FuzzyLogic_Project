function paper_figures(outDir)
% Figures made for the course paper only (results/figures/paper). Nothing is scored or selected here.
%  fig1_design.png        study design (drawing)
%  fig4a_membership.png   all membership functions, evaluated from models/heart_risk_mamdani.fis
%  fig6_surface.png       two control surfaces, evaluated from the same file
%  fig8_roc.png           ROC curves of the external test from the stored scores; the AUCs must equal the stored ones
% The screenshots of the app in a small window come from paper_app_screenshots.m.
arguments
    outDir (1, 1) string = fullfile(fileparts(mfilename('fullpath')), '..', 'results', 'figures', 'paper')
end
here = fileparts(mfilename('fullpath'));
if ~isfolder(outDir)
    mkdir(outDir);
end
ink = [0.1 0.1 0.1];
grey = [0.4 0.4 0.4];
blue = [37 125 224] / 255;
orange = [244 114 48] / 255;
aqua = [0 184 148] / 255;
yellow = [242 166 0] / 255;
plum = [138 47 94] / 255;
green = [0 138 23] / 255;

% 1. study design
f = figure('Visible', 'off', 'Theme', 'light', 'Color', 'w', 'Units', 'centimeters', 'Position', [1 1 16 8.6]);
ax = axes(f, 'Position', [0 0 1 1], 'XLim', [0 160], 'YLim', [0 86], 'Visible', 'off');
hold(ax, 'on');
box_(ax, [2 62 44 20], blue, ["Cleveland data", "303 patients", "5 inputs, 139 diseased"]);
box_(ax, [58 62 44 20], grey, ["Outer loop", "10 " + char(215) + " 5 stratified folds", "50 test folds"]);
box_(ax, [114 62 44 20], grey, ["Inner loop", "5 folds in each training set:", "setting and threshold"]);
box_(ax, [58 33 44 18], grey, ["Each test fold scored once", "mean AUC of 50 folds", "(internal estimate)"]);
box_(ax, [2 33 44 18], blue, ["Final models", "trained on all 303 patients,", "then locked"]);
box_(ax, [2 4 44 18], orange, ["Hungarian data", "293 patients", "never used for tuning"]);
box_(ax, [58 4 44 18], orange, ["External test", "each model scored once", "AUC, DeLong test"]);
box_(ax, [114 4 44 47], [0.75 0.75 0.75], ["Six models, same inputs", "Mamdani FIS", "ANFIS", "Logistic regression", "Random forest", "SVM (RBF kernel)", "Gradient boosting"]);
arrow_(ax, [46 72], [58 72]);
arrow_(ax, [102 74], [114 74]);
arrow_(ax, [114 68], [102 68]);
arrow_(ax, [80 62], [80 51]);
arrow_(ax, [24 62], [24 51]);
arrow_(ax, [24 33], [24 22]);
arrow_(ax, [46 13], [58 13]);
exportgraphics(f, fullfile(outDir, 'fig1_design.png'), 'Resolution', 300);
close(f);

% 4a. membership functions
fis = readfis(fullfile(here, 'models', 'heart_risk_mamdani.fis'));
vars = [fis.Inputs fis.Outputs];
titles = ["Age (years)", "Typical angina (0 / 1)", "HR% (percent of predicted)", "Oldpeak (mm)", "Exercise-induced angina (0 / 1)", "Output: risk score (0" + char(8211) + "100)"];
labelAt = {[35 60 78], [0.2 0.8], [52 77.5 110], [0.02 1.5 4.5], [0.2 0.8], [10 50 90]};
colors = [blue; orange; aqua];
f = figure('Visible', 'off', 'Theme', 'light', 'Color', 'w', 'Units', 'centimeters', 'Position', [1 1 16 8.6]);
tl = tiledlayout(f, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
for v = 1:6
    ax = nexttile(tl);
    hold(ax, 'on');
    r = vars(v).Range;
    x = linspace(r(1), r(2), 1001);
    mf = vars(v).MembershipFunctions;
    for k = 1:numel(mf)
        plot(ax, x, evalmf(mf(k), x), 'Color', colors(k, :), 'LineWidth', 1.6);
        a = labelAt{v}(k);
        h = 'center';
        if a == 0.02
            h = 'left';
        elseif a == 78
            a = 80;
            h = 'right';
        end
        y = 1.04;
        if mf(k).Name == "Borderline"
            y = 1.17;       % second line, because the set is narrow
        end
        text(ax, a, y, mf(k).Name, 'Color', ink, 'FontSize', 8, 'FontName', 'Helvetica', 'HorizontalAlignment', h, 'VerticalAlignment', 'bottom');
    end
    set(ax, 'XLim', r, 'YLim', [0 1.32], 'YTick', [0 0.5 1], 'FontSize', 8, 'FontName', 'Helvetica', 'TickDir', 'out', 'Box', 'off', ...
        'XColor', ink, 'YColor', ink, 'YGrid', 'on', 'GridColor', [0.86 0.86 0.86], 'GridAlpha', 1);
    xlabel(ax, titles(v), 'FontSize', 8.5);
    if mod(v, 3) == 1
        ylabel(ax, 'Membership', 'FontSize', 8.5);
    end
end
exportgraphics(f, fullfile(outDir, 'fig4a_membership.png'), 'Resolution', 300);
close(f);

% 6. control surfaces
op = linspace(0, 6.5, 40);
second = {linspace(40, 130, 40), linspace(25, 80, 40)};
yname = ["HR%", "Age (years)"];
head = ["(a) age 60, typical angina 1, exercise angina 0", "(b) HR% 78, typical angina 1, exercise angina 0"];
f = figure('Visible', 'off', 'Theme', 'light', 'Color', 'w', 'Units', 'centimeters', 'Position', [1 1 16 7.4]);
tl = tiledlayout(f, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for p = 1:2
    [X1, X2] = meshgrid(op, second{p});
    n = numel(X1);
    if p == 1
        in = [60 * ones(n, 1), ones(n, 1), X2(:), X1(:), zeros(n, 1)];
    else
        in = [X2(:), ones(n, 1), 78 * ones(n, 1), X1(:), zeros(n, 1)];
    end
    ax = nexttile(tl);
    surf(ax, X1, X2, reshape(evalfis(fis, in), size(X1)), 'EdgeColor', [0.25 0.25 0.25], 'LineWidth', 0.3);
    view(ax, -40, 28);
    set(ax, 'FontSize', 8, 'FontName', 'Helvetica', 'XColor', ink, 'YColor', ink, 'ZColor', ink, ...
        'XLim', [0 6.5], 'YLim', second{p}([1 end]), 'ZLim', [45 85], 'CLim', [45 85]);
    xlabel(ax, 'Oldpeak (mm)', 'FontSize', 8.5);
    ylabel(ax, yname(p), 'FontSize', 8.5);
    zlabel(ax, 'Risk score', 'FontSize', 8.5);
    title(ax, head(p), 'FontSize', 8.5, 'FontWeight', 'normal', 'Color', ink);
end
exportgraphics(f, fullfile(outDir, 'fig6_surface.png'), 'Resolution', 300);
close(f);

% 8. ROC curves of the external test
root = fullfile(here, '..', 'results');
A = readtable(fullfile(root, 'external_hungarian', 'scores.csv'));
B = readtable(fullfile(root, 'stage7_ml', 'external', 'scores.csv'));
Y = readtable(fullfile(root, 'external_hungarian', 'outcome.csv'));
assert(isequal(A.line, Y.line) && isequal(B.line, Y.line) && height(Y) == 293);
Ma = readtable(fullfile(root, 'external_hungarian', 'metrics.csv'), 'TextType', 'string');
Mb = readtable(fullfile(root, 'stage7_ml', 'external', 'metrics.csv'), 'TextType', 'string');
keep = ["analysis", "model", "auc", "sensitivity", "specificity"];
M = [Ma(:, keep); Mb(:, keep)];
M = M(M.analysis == "main", :);
S = [A(:, ["score_mamdani", "score_anfis", "score_logreg"]) B(:, ["score_rf", "score_svm", "score_gb"])];
panel = {["logreg", "anfis", "mamdani"], ["rf", "svm", "gb", "mamdani"]};
pc = {[aqua; orange; blue], [yellow; plum; green; blue]};
pn = {["Logistic regression", "ANFIS", "Mamdani"], ["Random forest", "SVM (RBF)", "Gradient boosting", "Mamdani"]};
f = figure('Visible', 'off', 'Theme', 'light', 'Color', 'w', 'Units', 'centimeters', 'Position', [1 1 16 8.2]);
tl = tiledlayout(f, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for p = 1:2
    ax = nexttile(tl);
    hold(ax, 'on');
    plot(ax, [0 1], [0 1], '--', 'Color', grey, 'LineWidth', 1);
    n = numel(panel{p});
    h = gobjects(1, n);
    label = strings(1, n);
    for k = 1:n
        s = S.("score_" + panel{p}(k));
        t = [inf; sort(unique(s), 'descend')];
        tpr = arrayfun(@(q) mean(s(Y.y == 1) >= q), t);
        fpr = arrayfun(@(q) mean(s(Y.y == 0) >= q), t);
        m = M(M.model == panel{p}(k), :);
        assert(height(m) == 1 && abs(trapz(fpr, tpr) - m.auc) < 1e-12, 'AUC differs from the stored one');
        h(k) = plot(ax, fpr, tpr, '-', 'Color', pc{p}(k, :), 'LineWidth', 1.5 + 0.5 * (k == n), 'LineJoin', 'round');
        label(k) = sprintf('%s, %.3f', pn{p}(k), m.auc);
    end
    for k = 1:n
        m = M(M.model == panel{p}(k), :);
        plot(ax, 1 - m.specificity, m.sensitivity, 'o', 'MarkerSize', 7, 'MarkerFaceColor', pc{p}(k, :), 'MarkerEdgeColor', 'w', 'LineWidth', 1.2);
    end
    l = legend(ax, h([n 1:n-1]), label([n 1:n-1]), 'Location', 'southeast', 'Box', 'off', 'FontSize', 8, 'TextColor', ink);
    l.ItemTokenSize = [16 10];
    set(ax, 'XLim', [0 1], 'YLim', [0 1], 'XTick', 0:0.2:1, 'YTick', 0:0.2:1, 'FontSize', 8, 'FontName', 'Helvetica', 'TickDir', 'out', ...
        'Box', 'off', 'XColor', ink, 'YColor', ink, 'YGrid', 'on', 'GridColor', [0.86 0.86 0.86], 'GridAlpha', 1);
    axis(ax, 'square');
    xlabel(ax, ['1 ' char(8722) ' specificity'], 'FontSize', 8.5);
    ylabel(ax, 'Sensitivity', 'FontSize', 8.5);
end
exportgraphics(f, fullfile(outDir, 'fig8_roc.png'), 'Resolution', 300);
close(f);
disp('paper figures: done');
end

function box_(ax, p, c, lines)
rectangle(ax, 'Position', p, 'Curvature', 0.12, 'EdgeColor', c, 'LineWidth', 1.3, 'FaceColor', 'w');
n = numel(lines);
step = min(5.2, (p(4) - 4) / n);
y = p(2) + p(4) / 2 + step * (n - 1) / 2;
for i = 1:n
    w = 'normal';
    if i == 1
        w = 'bold';
    end
    text(ax, p(1) + p(3) / 2, y - step * (i - 1), lines(i), 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
        'FontName', 'Helvetica', 'FontSize', 8.5, 'FontWeight', w, 'Color', [0.1 0.1 0.1]);
end
end

function arrow_(ax, a, b)
d = (b - a) / norm(b - a);
q = [-d(2) d(1)];
plot(ax, [a(1) b(1) - 2 * d(1)], [a(2) b(2) - 2 * d(2)], '-', 'Color', [0.35 0.35 0.35], 'LineWidth', 1.2);
v = [b; b - 3 * d + 1.4 * q; b - 3 * d - 1.4 * q];
patch(ax, v(:, 1), v(:, 2), [0.35 0.35 0.35], 'EdgeColor', 'none');
end
