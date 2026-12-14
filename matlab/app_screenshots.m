function app_screenshots(outDir)
% Screenshots of the Fuzzy Logic Designer app with the final Mamdani model (models/heart_risk_mamdani.fis,
% the copy with the corrected name of the chest pain input, see make_submission_fis.m).
% The pictures are taken by the app window itself (matlab.internal.webwindow/getScreenshot) and are not edited. The app's
% documents are reached through undocumented properties, which can change with the MATLAB release (written for R2026b).
% The light theme is set for this session only. Run: matlab -nodesktop -r "app_screenshots; exit"
arguments
    outDir (1, 1) string = fullfile(fileparts(mfilename('fullpath')), '..', 'results', 'figures', 'app')
end
here = fileparts(mfilename('fullpath'));
addpath(here);
example = [68 1 83 1.8 0];      % invented input values for the rule inference view, not a patient record
if ~isfolder(outDir)
    mkdir(outDir);
end
s = settings;
s.matlab.appearance.MATLABTheme.TemporaryValue = 'Light';
fis = readfis(fullfile(here, 'models', 'heart_risk_mamdani.fis'));
app = fuzzyLogicDesigner(fis);
pause(15);
warning('off', 'MATLAB:structOnObject');
a = struct(app);
m = struct(a.DocumentManager);
w = struct(a.Container).Window;
w.Position = [5 60 1430 810];
pause(3);
shot(w, outDir, "app_1_overview");
a.Container.LeftCollapsed = true;
a.Container.RightCollapsed = true;
a.Container.ToolstripCollapsed = true;
pause(3);
focus(m.VariablePlotDocument);
pause(3);
for i = 1:5
    selectVar(m.VariablePlotDocument, "input", i);
    pause(3);
    shot(w, outDir, "app_3_mf_" + fis.Inputs(i).Name);
end
selectVar(m.VariablePlotDocument, "output", 1);
pause(3);
shot(w, outDir, "app_3_mf_risk");

a.Container.LeftCollapsed = false;
addRuleDoc(app);
pause(4);
m = struct(a.DocumentManager);
focus(m.RuleEditorDocument);
a.Container.LeftCollapsed = true;
pause(4);
t = findall(m.RuleEditorDocument.getDocument().Figure, 'Type', 'uitable');
listed = string(t.Data);
T = readtable(fullfile(here, '..', 'data', 'rules', 'cleveland_rule_tables.csv'), 'TextType', 'string');
T = sortrows(T(T.repeat == 0 & T.outer_fold == 0 & T.inner_fold == 0 & T.m == 2, :), 'rule');
assert(isequal(size(listed), [108 3]) && isequal(listed(:, 1), rule_text(T)) && all(listed(:, 2) == "1"), 'the rules shown by the app differ from the stored table');
writelines(compose("%d\t%s", (1:108)', listed(:, 1)), fullfile(outDir, "app_4_rule_list.txt"));
disp('M6: the rule editor lists 108 rules; every text and weight equals the stored table');
for r = [1 28 55 82]
    scroll(t, 'row', r);
    pause(2);
    shot(w, outDir, compose("app_4_rules_%03d", r));
end

addContSurfDoc(app);
pause(8);
m = struct(a.DocumentManager);
f = m.ControlSurfaceDocument.getDocument().Figure;
choose(f, "age", "hr_pct");
choose(f, "typical_angina", "oldpeak");
e = findall(f, 'Type', 'uieditfield');
old = e.Value;
e.Value = "[60 1 NaN NaN 0]";
e.ValueChangedFcn(e, struct('PreviousValue', old, 'Value', e.Value));
n = findall(f, 'Type', 'uispinner');
for i = 1:numel(n)
    n(i).Value = 37;
    n(i).ValueChangedFcn(n(i), struct('PreviousValue', 15, 'Value', 37));
end
pause(5);
disp(findall(f, 'Type', 'uidropdown'));
disp(e.Value);
shot(w, outDir, "app_6_surface");

% Page zoom 75% for the last two views, so that all inputs and the output fit into one picture.
executeJS(w, "var b=document.body; b.style.zoom='0.75'; b.style.width='133.333vw'; b.style.height='133.333vh'; 'ok'");
pause(2);
w.Position = [5 60 1420 805];
focus(m.FISPlotDocument);
pause(5);
shot(w, outDir, "app_2_fis_plot");

addRuleInfDoc(app);
pause(6);
m = struct(a.DocumentManager);
f = m.RuleInferenceDocument.getDocument().Figure;
e = findall(f, 'Type', 'uieditfield');
old = e.Value;
e.Value = "[" + join(string(example), " ") + "]";
e.ValueChangedFcn(e, struct('PreviousValue', old));
pause(6);
scroll(f, 'bottom');
pause(4);
shot(w, outDir, "app_5_rule_inference_bottom");
scroll(f, 'top');
pause(4);
shot(w, outDir, "app_5_rule_inference_top");

fprintf('score of the example [%s]: %.4f\n', join(string(example), " "), evalfis(fis, example));
end

function choose(f, from, to)
d = findall(f, 'Type', 'uidropdown');
d = d(string({d.Value}) == from);
d.Value = to;
d.ValueChangedFcn(d, struct('PreviousValue', from, 'Value', to));
pause(3);
end

function x = rule_text(T)
age = ["Young"; "Middle"; "Old"];
cp = ["No"; "Yes"];
hr = ["Low"; "Reduced"; "Adequate"];
op = ["Normal"; "Borderline"; "Marked"];
ex = ["No"; "Yes"];
x = compose("If age is %s and typical_angina is %s and hr_pct is %s and oldpeak is %s and exang is %s then risk is %s", ...
    [age(T.age_mf), cp(T.cp_mf), hr(T.hr_mf), op(T.op_mf), ex(T.ex_mf), T.label]);
end

function shot(w, outDir, name)
img = getScreenshot(w);
assert(~isempty(img), 'no picture');
imwrite(img, fullfile(outDir, name + ".png"));
fprintf('%s: %d x %d\n', name, size(img, 2), size(img, 1));
end
