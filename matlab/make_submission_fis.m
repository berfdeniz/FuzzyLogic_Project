function make_submission_fis(outFile)
% Copy of the final Mamdani model in which only names are corrected: the input cp_asym is chest pain code 4 of the UCI
% files. The UCI documentation calls this code asymptomatic, but the raw files show that it marks typical angina
% (validation/chest_pain_code_check.py). The input is therefore called typical_angina with the sets No and Yes.
% All numbers (membership functions, 108 rules, operators) must stay equal to models/heart_risk_mamdani_final.fis.
arguments
    outFile (1, 1) string = fullfile(fileparts(mfilename('fullpath')), 'models', 'heart_risk_mamdani.fis')
end
here = fileparts(mfilename('fullpath'));
addpath(here);
lastwarn('');
old = readfis(fullfile(here, 'models', 'heart_risk_mamdani_final.fis'));
fis = old;
assert(fis.Inputs(2).Name == "cp_asym" && isequal([fis.Inputs(2).MembershipFunctions.Name], ["NonAsymptomatic", "Asymptomatic"]), 'unexpected input names');
fis.Name = "heart_risk_mamdani";
fis.Inputs(2).Name = "typical_angina";
fis.Inputs(2).MembershipFunctions(1).Name = "No";
fis.Inputs(2).MembershipFunctions(2).Name = "Yes";
writeFIS(fis, outFile);
new = readfis(outFile);
assert(isequal([new.Inputs.Name], ["age", "typical_angina", "hr_pct", "oldpeak", "exang"]) && new.Outputs.Name == old.Outputs.Name, 'wrong names in the file');
for k = ["AndMethod", "OrMethod", "ImplicationMethod", "AggregationMethod", "DefuzzificationMethod"]
    assert(string(new.(k)) == string(old.(k)), 'an operator changed');
end
a = [old.Inputs, old.Outputs];
b = [new.Inputs, new.Outputs];
for i = 1:numel(a)
    assert(isequal(a(i).Range, b(i).Range) && isequal([a(i).MembershipFunctions.Type], [b(i).MembershipFunctions.Type]) && isequal({a(i).MembershipFunctions.Parameters}, {b(i).MembershipFunctions.Parameters}), 'a membership function changed');
end
assert(isequal(vertcat(old.Rules.Antecedent), vertcat(new.Rules.Antecedent)) && isequal(vertcat(old.Rules.Consequent), vertcat(new.Rules.Consequent)) ...
    && isequal([old.Rules.Weight], [new.Rules.Weight]) && isequal([old.Rules.Connection], [new.Rules.Connection]) && numel(new.Rules) == 108, 'the rule base changed');
[p, q, r, s, t] = ndgrid(25:5:80, [0 1], 40:5:130, 0:0.5:6.5, [0 1]);
X = [p(:), q(:), r(:), s(:), t(:)];
D = readtable(fullfile(here, '..', 'results', 'stage5_5', 'inputs.csv'));
X = [X; D{:, ["age", "cp_asym", "hr_pct", "oldpeak", "exang"]}];
gap = max(abs(evalfis(old, X, quiet_options()) - evalfis(new, X, quiet_options())));
assert(gap == 0, 'the copy gives other scores');
[text, id] = lastwarn;
assert(isempty(text), 'MATLAB warning: %s %s', id, text);
fprintf('submission model: only names differ; scores equal on %d grid points and %d Cleveland records\n', numel(p), height(D));
end
