function fis = build_mamdani(labels, op)
% NOT YET EXECUTED. Mamdani system: 5 inputs, 108 rules, max aggregation, centroid.
% labels: output-set index of each rule (1 Low, 2 Medium, 3 High), first input slowest.
% op: "min" (main model) or "prod" (sensitivity analysis); it sets AND and implication together.
arguments
    labels (108, 1) double {mustBeMember(labels, [1 2 3])}
    op (1, 1) string {mustBeMember(op, ["min", "prod"])} = "min"
end
P = load_fixture("mf_parameters");
fis = mamfis('Name', "heart_risk_mamdani", 'AndMethod', op, 'ImplicationMethod', op, ...
    'AggregationMethod', "max", 'DefuzzificationMethod', "centroid");
names = ["age", "cp_asym", "hr_pct", "oldpeak", "exang", "risk"];
for v = names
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
fis = addRule(fis, [rule_antecedents([3 2 3 3 2]), labels, ones(108, 2)]);
end
