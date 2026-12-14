function result_figures(outDir)
% Figures of the results, drawn from the stored result files only. Nothing is scored or selected here; the AUCs of the
% ROC curves must equal the stored ones. Files: results/figures/results_1 to results_4 (PNG, 300 dpi).
arguments
    outDir (1, 1) string = fullfile(fileparts(mfilename('fullpath')), '..', 'results', 'figures')
end
root = fullfile(fileparts(mfilename('fullpath')), '..', 'results');
lastwarn('');
models = ["mamdani", "anfis", "logreg"];
names = ["Mamdani", "ANFIS", "Logistic regression"];
color = [37 125 224; 244 114 48; 0 184 148] / 255;
ink = [0.1 0.1 0.1];
grey = [0.4 0.4 0.4];
line0 = [0.86 0.86 0.86];
font = 'Helvetica';

% 1. AUC of the 50 outer folds
F = readtable(fullfile(root, 'stage5_6', 'metrics_folds.csv'), 'TextType', 'string');
[f, ax] = canvas(15, 7.2);
yline(ax, 0.5, '--', 'Color', grey, 'LineWidth', 1.2);
text(ax, 0.42, 0.508, 'chance level 0.5', 'Color', grey, 'FontSize', 8, 'FontName', font, 'VerticalAlignment', 'bottom');
for k = 1:3
    a = F.auc(F.model == models(k));
    assert(numel(a) == 50);
    q = prctile_linear(a, [2.5 97.5]);
    shift = 0.30 * (mod((1:50)' * 0.618034, 1) - 0.5);
    scatter(ax, k - 0.14 + shift, a, 22, color(k, :), 'filled', 'MarkerFaceAlpha', 0.45, 'MarkerEdgeColor', 'none');
    plot(ax, [k k] + 0.24, q, '-', 'Color', color(k, :), 'LineWidth', 2);
    plot(ax, k + 0.24, mean(a), 'o', 'MarkerSize', 8, 'MarkerFaceColor', color(k, :), 'MarkerEdgeColor', 'w', 'LineWidth', 1.2);
    text(ax, k + 0.30, mean(a), sprintf('%.3f', mean(a)), 'FontSize', 9, 'FontName', font, 'Color', ink);
end
set(ax, 'XLim', [0.4 3.6], 'XTick', 1:3, 'XTickLabel', names, 'YLim', [0.48 1]);
ylabel(ax, 'AUC, outer test folds');
save_figure(f, outDir, "results_1_outer_auc.png");

% 2. ROC curves of the external test
S = readtable(fullfile(root, 'external_hungarian', 'scores.csv'));
Y = readtable(fullfile(root, 'external_hungarian', 'outcome.csv'));
M = readtable(fullfile(root, 'external_hungarian', 'metrics.csv'), 'TextType', 'string');
M = M(M.analysis == "main", :);
assert(isequal(S.line, Y.line) && height(S) == 293);
[f, ax] = canvas(11, 10.4);
plot(ax, [0 1], [0 1], '--', 'Color', grey, 'LineWidth', 1.2);
h = gobjects(1, 3);
for k = [2 1 3]
    s = S.("score_" + models(k));
    t = [inf; sort(unique(s), 'descend')];
    tpr = arrayfun(@(v) mean(s(Y.y == 1) >= v), t);
    fpr = arrayfun(@(v) mean(s(Y.y == 0) >= v), t);
    m = M(M.model == models(k), :);
    assert(abs(trapz(fpr, tpr) - m.auc) < 1e-12, 'AUC differs from the stored one');
    h(k) = plot(ax, fpr, tpr, '-', 'Color', color(k, :), 'LineWidth', 2, 'LineJoin', 'round');
end
for k = 1:3
    m = M(M.model == models(k), :);
    plot(ax, 1 - m.specificity, m.sensitivity, 'o', 'MarkerSize', 9, 'MarkerFaceColor', color(k, :), 'MarkerEdgeColor', 'w', 'LineWidth', 1.6);
end
label = strings(1, 3);
for k = 1:3
    label(k) = sprintf('%s, AUC %.3f', names(k), M.auc(M.model == models(k)));
end
legend(ax, h, label, 'Location', 'southeast', 'Box', 'off', 'FontSize', 9, 'TextColor', ink);
text(ax, 0.985, 0.235, 'dots: locked thresholds', 'FontSize', 8, 'FontName', font, 'Color', grey, 'HorizontalAlignment', 'right');
set(ax, 'XLim', [0 1], 'YLim', [0 1], 'XTick', 0:0.2:1, 'YTick', 0:0.2:1);
axis(ax, 'square');
xlabel(ax, ['1 ' char(8722) ' specificity']);
ylabel(ax, 'Sensitivity');
save_figure(f, outDir, "results_2_external_roc.png");

% 3. AUC differences of the sensitivity analyses C, E, F and G
C = readtable(fullfile(root, 'stage5_7', 'package2', 'C_auc_difference.csv'));
E = readtable(fullfile(root, 'stage5_7', 'package4_E', 'E_auc_differences.csv'), 'TextType', 'string');
H = readtable(fullfile(root, 'stage5_7', 'package4_F', 'F_auc_differences.csv'), 'TextType', 'string');
G = readtable(fullfile(root, 'stage5_7', 'package5_G', 'G_auc_differences.csv'), 'TextType', 'string');
v = ["difference_mean", "difference_p2_5", "difference_p97_5"];
D = [C{1, v}; E{1, v}; H{H.model == "mamdani", v}; H{H.model == "anfis", v}; H{H.model == "logreg", v}; G{1, v}];
rows = ["Product operator, Mamdani", "No order constraints, Mamdani", "HR% with 220 " + char(8722) + " age, " + ["Mamdani", "ANFIS", "logistic regression"], "Four chest pain categories, Mamdani"];
[f, ax] = canvas(16, 6.6);
set(ax, 'Units', 'normalized', 'Position', [0.40 0.17 0.58 0.80]);
xline(ax, 0, '--', 'Color', grey, 'LineWidth', 1.2);
for i = 1:6
    plot(ax, D(i, 2:3), [i i], '-', 'Color', color(1, :), 'LineWidth', 2);
    plot(ax, D(i, 1), i, 'o', 'MarkerSize', 8, 'MarkerFaceColor', color(1, :), 'MarkerEdgeColor', 'w', 'LineWidth', 1.2);
    text(ax, 0.072, i, strrep(sprintf('%+.4f', D(i, 1)), '-', char(8722)), 'FontSize', 9, 'FontName', font, 'Color', ink, 'HorizontalAlignment', 'right');
end
set(ax, 'YDir', 'reverse', 'YLim', [0.4 6.6], 'YTick', 1:6, 'YTickLabel', rows, 'XLim', [-0.06 0.074], 'XTick', -0.06:0.02:0.06, 'XTickLabel', strrep(compose('%.2f', -0.06:0.02:0.06), '-', char(8722)));
ax.YGrid = 'off';
ax.XGrid = 'on';
xlabel(ax, 'AUC difference from the main analysis');
save_figure(f, outDir, "results_3_sensitivity.png");

% 4. Case mix: distributions of the three continuous inputs
raw = {read_raw(fullfile(root, '..', 'data', 'raw', 'processed.cleveland.data')), read_raw(fullfile(root, '..', 'data', 'raw', 'processed.hungarian.data'))};
CM = readtable(fullfile(root, 'external_hungarian', 'case_mix.csv'), 'TextType', 'string');
f = figure('Visible', 'off', 'Color', 'w', 'Units', 'centimeters', 'Position', [2 2 17 6.2], 'Theme', 'light');
T = tiledlayout(f, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
site = ["cleveland", "hungarian"];
edges = {25:5:80, 40:5:120, -0.25:0.5:6.25};
titles = ["Age (years)", "HR% (percent of predicted)", "Oldpeak (mm)"];
variables = ["age", "hr_pct", "oldpeak"];
set_colors = [0.45 0.45 0.45; color(1, :)];
for j = 1:3
    ax = nexttile(T);
    style(ax);
    hold(ax, 'on');
    for d = 1:2
        x = raw{d}(:, j);
        c = CM(CM.data == site(d) & CM.variable == variables(j), :);
        assert(numel(x) == c.n && abs(mean(x) - c.mean) < 1e-9, 'case mix differs from the stored table');
        n = histcounts(x, edges{j}) / numel(x) * 100;
        assert(abs(sum(n) - 100) < 1e-9, 'a value lies outside the bins');
        stairs(ax, edges{j}, [n, n(end)], '-', 'Color', set_colors(d, :), 'LineWidth', 2);
    end
    xlabel(ax, titles(j));
    xlim(ax, edges{j}([1 end]));
    if j == 1
        ylabel(ax, 'Share of records (%)');
        legend(ax, ["Cleveland (n = 303)", "Hungary (n = 293)"], 'Box', 'off', 'FontSize', 8, 'Location', 'northwest', 'TextColor', ink);
        ylim(ax, [0 36]);
    end
end
save_figure(f, outDir, "results_4_case_mix.png");
[text_, id] = lastwarn;
assert(isempty(text_), 'MATLAB warning: %s %s', id, text_);
fprintf('complete: 4 figures\n');

    function [f, ax] = canvas(w, height)
        f = figure('Visible', 'off', 'Color', 'w', 'Units', 'centimeters', 'Position', [2 2 w height], 'Theme', 'light');
        ax = axes(f);
        style(ax);
        hold(ax, 'on');
    end

    function style(ax)
        set(ax, 'FontName', font, 'FontSize', 9, 'XColor', ink, 'YColor', ink, 'Box', 'off', 'TickDir', 'out', 'TickLength', [0.006 0.006], 'YGrid', 'on', ...
            'GridColor', line0, 'GridAlpha', 1, 'GridLineStyle', '-', 'LineWidth', 0.5, 'Layer', 'bottom');
    end
end

function save_figure(f, outDir, name)
exportgraphics(f, fullfile(outDir, name), 'Resolution', 300, 'BackgroundColor', 'white');
close(f);
end

function q = prctile_linear(a, p)
% Linear interpolation between order statistics, as in the stored summaries.
a = sort(a(:));
x = (numel(a) - 1) * p / 100 + 1;
q = a(floor(x))' + (x - floor(x)) .* (a(ceil(x)) - a(floor(x)))';
end

function X = read_raw(file)
R = readcell(file, 'FileType', 'text', 'Delimiter', ',');
V = nan(size(R, 1), 3);
need = [1 8 10 9 3];
keep = true(size(R, 1), 1);
for i = 1:size(R, 1)
    ok = cellfun(@(c) isnumeric(c) && isscalar(c) && c ~= -9, R(i, need));
    keep(i) = all(ok);
    if keep(i)
        V(i, :) = [R{i, 1}, 100 * R{i, 8} / (208 - 0.7 * R{i, 1}), R{i, 10}];
    end
end
X = V(keep, :);
end
