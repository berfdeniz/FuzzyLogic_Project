function R = check_mamdani()
% NOT YET EXECUTED. M1-M6 with synthetic rule tables and the final membership functions.
rules = load_fixture("mamdani_rules");
expected = load_fixture("mamdani_expected");
points = load_fixture("points");
P = load_fixture("mf_parameters");
X = points{:, ["age", "cp_asym", "hr_pct", "oldpeak", "exang"]};
tables = unique(rules.table_id, 'stable')';
opt = quiet_options();
R = table();

% M1 open shoulders
lastwarn('');
L = labels_of(rules, tables(end));
[text, fis] = evalc('build_mamdani(L, "min")');
stored = [];
wanted = [];
for j = 1:5
    Q = P(P.variable == string(fis.Inputs(j).Name), :);
    for i = 1:height(Q)
        p = [Q.p1(i), Q.p2(i), Q.p3(i), Q.p4(i)];
        wanted = [wanted, p(~isnan(p))]; %#ok<AGROW>
        stored = [stored, fis.Inputs(j).MembershipFunctions(i).Parameters]; %#ok<AGROW>
    end
end
R = [R; result_row("M1", "open-shoulder parameters (+/-1000) stored unchanged", pass_if(isequal(stored, wanted)), ...
    "warnings while building: " + string(count(string(text), "Warning:")) + "; last: " + string(lastwarn), ...
    "parameters identical; warnings recorded")];

% M2 NoRuleFiredMessage = "error"
noError = true;
message = "no error";
try
    evalfis(fis, X, opt);
catch e
    noError = false;
    message = string(e.message);
end
R = [R; result_row("M2a", "a rule fires at every point (inside, corners, up to 50% outside)", pass_if(noError), ...
    message, "no error on " + string(size(X, 1)) + " points")];
gap = mamfis('Name', "gap_control");
gap = addInput(gap, [0 10], 'Name', "x");
gap = addMF(gap, "x", "trapmf", [0 0 2 4], 'Name', "left");
gap = addMF(gap, "x", "trapmf", [6 8 10 10], 'Name', "right");
gap = addOutput(gap, [0 100], 'Name', "risk");
gap = addMF(gap, "risk", "trimf", [0 25 50], 'Name', "a");
gap = addMF(gap, "risk", "trimf", [50 75 100], 'Name', "b");
gap = addRule(gap, [1 1 1 1; 2 2 1 1]);
raised = false;
message = "no error";
try
    evalfis(gap, 5, opt);
catch e
    raised = true;
    message = string(e.message);
end
R = [R; result_row("M2b", "control: the setting raises an error where no rule fires", pass_if(raised), message, ...
    "error raised")];
closed = fis;
for j = [1 3 4]
    for i = [1 3]
        p = closed.Inputs(j).MembershipFunctions(i).Parameters;
        closed.Inputs(j).MembershipFunctions(i).Parameters = min(max(p, closed.Inputs(j).Range(1)), closed.Inputs(j).Range(2));
    end
end
raised = false;
message = "no error";
try
    evalfis(closed, [85 1 88 1.2 0], opt);
catch e
    raised = true;
    message = string(e.message);
end
R = [R; result_row("M2c", "closed shoulders, age 85 (outside 25-80): error raised", "INFO", string(raised) + "; " + message, ...
    "recorded; read together with M5 (no error is expected if evalfis clips inputs)")];

% M3 sampling and reachable range
default = evalfisOptions;
centre = [30 0 100 0.2 0];
low = build_mamdani(ones(108, 1), "min");
high = build_mamdani(3 * ones(108, 1), "min");
[~, ~, ~, aggregated] = evalfis(low, centre);
ends = [evalfis(low, centre), evalfis(high, centre)];
R = [R; result_row("M3", "default number of output samples", pass_if(default.NumSamplePoints == 101 && numel(aggregated) == 101), ...
    "option " + string(default.NumSamplePoints) + ", aggregated output length " + string(numel(aggregated)), "101")];
e1 = expected(expected.op == "min" & expected.point == 1, :);
python = [e1.score(e1.table_id == "all_low"), e1.score(e1.table_id == "all_high")];
R = [R; result_row("M3", "reachable range: only Low / only High fully firing", pass_if(all(abs(ends - python) <= 1e-6)), ...
    compose("%.10f / %.10f", ends(1), ends(2)), compose("Python %.10f / %.10f, difference <= 1e-6", python(1), python(2)))];

% M4 equality with Python
worst = 0;
for t = tables
    for op = ["min", "prod"]
        f = build_mamdani(labels_of(rules, t), op);
        E = sortrows(expected(expected.table_id == t & expected.op == op, :), 'point');
        d = max(abs(evalfis(f, X, opt) - E.score));
        worst = max(worst, d);
        R = [R; result_row("M4", "table " + t + ", operator " + op, pass_if(d <= 1e-6), compose("%.3e", d), ...
            "max |MATLAB - Python| <= 1e-6")]; %#ok<AGROW>
    end
end
R = [R; result_row("M4", "all tables and operators", pass_if(worst <= 1e-6), compose("%.3e", worst), "<= 1e-6")];

% M5 does evalfis clip out-of-range inputs?
probe = sugfis('Name', "clip_probe");
probe = addInput(probe, [25 80], 'Name', "x");
probe = addMF(probe, "x", "trimf", [20 60 120], 'Name', "t");
probe = addOutput(probe, [0 1], 'Name', "u");
probe = addMF(probe, "u", "constant", 1, 'Name', "one");
probe = addRule(probe, [1 1 1 1]);
[~, ~, ~, ~, w] = evalfis(probe, 100, evalfisOptions('OutOfRangeInputValueMessage', "none"));
if abs(w - 20 / 60) < 1e-9
    behaviour = "not clipped (membership evaluated at 100)";
elseif abs(w - 40 / 60) < 1e-9
    behaviour = "clipped to the range limit 80";
else
    behaviour = "other";
end
R = [R; result_row("M5", "input 100 for range [25 80]", "INFO", compose("firing strength %.10f: ", w) + behaviour, "recorded")];

% M6 rule base and file for the app
t = tables(end);
S = sortrows(rules(rules.table_id == t, :), 'rule');
r = fis.Rules;
same = numel(r) == 108 && isequal(vertcat(r.Antecedent), S{:, ["age_mf", "cp_mf", "hr_mf", "op_mf", "ex_mf"]}) ...
    && isequal(vertcat(r.Consequent), S.out_mf) && all([r.Weight] == 1) && all([r.Connection] == 1);
R = [R; result_row("M6", "108 rules stored with the right sets, weight 1 and AND", pass_if(same), string(numel(r)) + " rules", ...
    "identical to the fixture")];
file = fullfile(fileparts(mfilename('fullpath')), 'results', 'mamdani_synthetic_check.fis');
writeFIS(fis, file);
back = readfis(file);
d = max(abs(evalfis(back, X, opt) - evalfis(fis, X, opt)));
R = [R; result_row("M6", "saved and reloaded .fis gives the same scores", pass_if(d <= 1e-6), compose("%.3e", d), "<= 1e-6")];
R = [R; result_row("M6", "all 108 rules visible in the app", "MANUAL", ...
    "run fuzzyLogicDesigner(readfis(""results/mamdani_synthetic_check.fis"")), then look at the rule editor and Rule Inference", ...
    "checked by eye; synthetic rules, so not a figure for the paper")];
end

function L = labels_of(rules, t)
S = sortrows(rules(rules.table_id == t, :), 'rule');
L = S.out_mf;
end
