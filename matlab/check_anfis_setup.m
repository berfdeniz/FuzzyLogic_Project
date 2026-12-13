function R = check_anfis_setup()
% NOT YET EXECUTED. K3-K5: initial ANFIS from genfis and the manually built equivalent.
D = load_fixture("anfis_data");
[X, y] = dataset(D, "n303");
types = ["gbellmf", "trapmf", "gbellmf", "gbellmf", "trapmf"];
opt = genfisOptions('GridPartition');
opt.NumMembershipFunctions = 2;
opt.InputMembershipFunctionType = types;
opt.OutputMembershipFunctionType = "constant";
manual = build_anfis("initial");
R = table();

% K3 size
g = genfis(X, y, opt);
outTypes = string({g.Outputs(1).MembershipFunctions.Type});
R = [R; result_row("K3", "genfis grid with 2 sets per input and constant output", ...
    pass_if(numel(g.Rules) == 32 && numel(outTypes) == 32 && all(outTypes == "constant")), ...
    string(numel(g.Rules)) + " rules, " + string(numel(outTypes)) + " output functions of type " + strjoin(unique(outTypes), "/"), ...
    "32 rules, 32 constants")];
gotTypes = strings(1, 5);
for j = 1:5
    gotTypes(j) = string(g.Inputs(j).MembershipFunctions(1).Type);
end
R = [R; result_row("K3", "input function types", pass_if(isequal(gotTypes, types)), strjoin(gotTypes, ", "), strjoin(types, ", "))];

% K4 ranges and initial gbell parameters
fromData = true;
for j = 1:5
    fromData = fromData && isequal(g.Inputs(j).Range, [min(X(:, j)), max(X(:, j))]);
end
R = [R; result_row("K4", "genfis takes input ranges from the data minimum and maximum", "INFO", string(fromData), "recorded")];
lo = [25 0 40 0 0];
hi = [80 1 130 6.5 1];
h = genfis([X; lo; hi], [y; 0; 1], opt);
dFormula = 0;
dManual = 0;
text = "";
for j = [1 3 4]
    for i = 1:2
        p = h.Inputs(j).MembershipFunctions(i).Parameters;
        c = [lo(j), hi(j)];
        dFormula = max(dFormula, max(abs(p - [(hi(j) - lo(j)) / 2, 2, c(i)])));
        dManual = max(dManual, max(abs(p - manual.Inputs(j).MembershipFunctions(i).Parameters)));
        text = text + compose("[%g %g %g] ", p(1), p(2), p(3));
    end
end
R = [R; result_row("K4", "initial gbell: a = (hi-lo)/2, b = 2, c in {lo, hi} for the model ranges", pass_if(dFormula <= 1e-9), ...
    compose("max difference %.2e; ", dFormula) + text, "<= 1e-9")];
R = [R; result_row("K4", "manually built system has the same gbell parameters", pass_if(dManual <= 1e-9), compose("%.2e", dManual), "<= 1e-9")];
for j = [2 5]
    for i = 1:2
        h.Inputs(j).MembershipFunctions(i).Parameters = manual.Inputs(j).MembershipFunctions(i).Parameters;
    end
end
T = dataset(D, "test");
q = quiet_options();
a = evalfis(train_anfis(h, X, y, 10), T, q);
b = evalfis(train_anfis(manual, X, y, 10), T, q);
R = [R; result_row("K4", "training from genfis and from the manual system (different starting constants)", pass_if(max(abs(a - b)) <= 1e-9), ...
    compose("max prediction difference %.2e", max(abs(a - b))), "<= 1e-9")];

% K5 trapmf parameters outside the input range
lastwarn('');
[text, f] = evalc('build_anfis("initial")');
mu = zeros(2, 2, 2);
in = [2 5];
for k = 1:2
    for i = 1:2
        for u = 1:2
            mu(i, u, k) = evalmf(f.Inputs(in(k)).MembershipFunctions(i), u - 1);
        end
    end
end
R = [R; result_row("K5", "binary trapmf accepted and crisp at 0 and 1", pass_if(isequal(mu, cat(3, eye(2), eye(2)))), ...
    "warnings while building: " + string(count(string(text), "Warning:")) + "; last: " + string(lastwarn), ...
    "memberships exactly 0/1; warnings recorded")];
end

function [X, y] = dataset(D, name)
S = D(D.dataset == name, :);
X = S{:, ["age", "cp_asym", "hr_pct", "oldpeak", "exang"]};
y = S.y;
end
