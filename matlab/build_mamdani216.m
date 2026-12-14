function fis = build_mamdani216(labels)
% Mamdani system of analysis G (protocol 5.7): chest pain cp with its four raw categories, 3 x 4 x 3 x 3 x 2 = 216 rules.
% Everything else equals build_mamdani.m: the other membership functions, min, min, max, centroid.
% labels: output-set index of each rule (1 Low, 2 Medium, 3 High), first input slowest.
arguments
    labels (216, 1) double {mustBeMember(labels, [1 2 3])}
end
P = load_fixture("mf_parameters");
cp = [0 0.5 1.4 1.6; 1.4 1.6 2.4 2.6; 2.4 2.6 3.4 3.6; 3.4 3.6 4.5 5];
cpNames = ["Typical", "Atypical", "NonAnginal", "Asymptomatic"];
fis = mamfis('Name', "heart_risk_mamdani216", 'AndMethod', "min", 'ImplicationMethod', "min", ...
    'AggregationMethod', "max", 'DefuzzificationMethod', "centroid");
for v = ["age", "cp", "hr_pct", "oldpeak", "exang", "risk"]
    if v == "cp"
        fis = addInput(fis, [1 4], 'Name', v);
        for i = 1:4
            fis = addMF(fis, v, "trapmf", cp(i, :), 'Name', cpNames(i));
        end
        continue
    end
    Q = P(P.variable == v, :);
    range = [Q.range_lo(1), Q.range_hi(1)];
    if v == "risk"
        fis = addOutput(fis, range, 'Name', v);
    else
        fis = addInput(fis, range, 'Name', v);
    end
    for i = 1:height(Q)
        p = [Q.p1(i), Q.p2(i), Q.p3(i), Q.p4(i)];
        fis = addMF(fis, v, Q.type(i), p(~isnan(p)), 'Name', Q.name(i));
    end
end
fis = addRule(fis, [rule_antecedents([3 4 3 3 2]), labels, ones(216, 2)]);
end
