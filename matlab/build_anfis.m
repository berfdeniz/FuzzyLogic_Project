function fis = build_anfis(setId)
% NOT YET EXECUTED. Zero-order Sugeno system with 2 sets per input and 32 rules, one constant per rule.
% setId: parameter set in fixture anfis_parameters ("initial", "moved" or "binary_gbell").
% The model ranges are written explicitly, so they never depend on the minimum and maximum of a training fold.
P = load_fixture("anfis_parameters");
P = P(P.set_id == setId, :);
R = load_fixture("mf_parameters");
fis = sugfis('Name', "heart_risk_anfis", 'AndMethod', "prod", 'DefuzzificationMethod', "wtaver");
for v = ["age", "cp_asym", "hr_pct", "oldpeak", "exang"]
    k = find(R.variable == v, 1);
    fis = addInput(fis, [R.range_lo(k), R.range_hi(k)], 'Name', v);
    Q = P(P.variable == v, :);
    for i = 1:height(Q)
        p = [Q.p1(i), Q.p2(i), Q.p3(i), Q.p4(i)];
        fis = addMF(fis, v, Q.type(i), p(~isnan(p)), 'Name', v + "_" + string(i));
    end
end
fis = addOutput(fis, [0 1], 'Name', "risk");
C = P(P.variable == "risk", :);
for r = 1:32
    fis = addMF(fis, "risk", "constant", C.p1(r), 'Name', "c" + string(r));
end
fis = addRule(fis, [rule_antecedents([2 2 2 2 2]), (1:32)', ones(32, 2)]);
end
