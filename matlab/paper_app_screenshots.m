function paper_app_screenshots(outDir)
% Screenshots of the Fuzzy Logic Designer for the course paper: the same app, file and method as app_screenshots.m, but with
% a smaller window, so that the text of the app stays readable on an A4 page. Only empty space at the right of two
% pictures is cut off; nothing else is edited.
% Run: matlab -nodesktop -r "paper_app_screenshots; exit"
arguments
    outDir (1, 1) string = fullfile(fileparts(mfilename('fullpath')), '..', 'results', 'figures', 'paper')
end
here = fileparts(mfilename('fullpath'));
example = [68 1 83 1.8 0];      % invented input values, not a patient record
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
a.Container.LeftCollapsed = true;
a.Container.RightCollapsed = true;
a.Container.ToolstripCollapsed = true;
w.Position = [5 60 900 520];
pause(4);
disp(w.Position);
focus(m.VariablePlotDocument);
pause(3);
selectVar(m.VariablePlotDocument, "input", 3);
pause(4);
shot(w, outDir, "fig4b_mf_editor_hr_pct");

a.Container.LeftCollapsed = false;
addRuleDoc(app);
pause(4);
m = struct(a.DocumentManager);
focus(m.RuleEditorDocument);
a.Container.LeftCollapsed = true;
pause(4);
t = findall(m.RuleEditorDocument.getDocument().Figure, 'Type', 'uitable');
assert(size(t.Data, 1) == 108);
w.Position = [5 60 1010 540];      % wide enough for the complete rule text
pause(3);
scroll(t, 'row', 61);
pause(3);
shot(w, outDir, "fig5a_rule_editor");

% Page zoom 75%, as in app_screenshots.m, so that all inputs and the output fit into one picture.
executeJS(w, "var b=document.body; b.style.zoom='0.75'; b.style.width='133.333vw'; b.style.height='133.333vh'; 'ok'");
pause(2);
w.Position = [5 60 1060 740];
focus(m.FISPlotDocument);
pause(5);
shot(w, outDir, "fig3_fis_plot", 0.735);

w.Position = [5 60 1060 640];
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
shot(w, outDir, "fig5b_rule_inference", 0.735);
fprintf('score of the example [%s]: %.4f\n', join(string(example), " "), evalfis(fis, example));
end

function shot(w, outDir, name, keep)
% keep: share of the width that is kept; the rest is empty space at the right of the two views with page zoom
arguments
    w
    outDir
    name
    keep = 1
end
img = getScreenshot(w);
assert(~isempty(img), 'no picture');
img = img(:, 1:round(keep * size(img, 2)), :);
imwrite(img, fullfile(outDir, name + ".png"));
fprintf('%s: %d x %d\n', name, size(img, 2), size(img, 1));
end
