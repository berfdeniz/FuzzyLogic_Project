function fis = crispify_binary(fis)
% NOT YET EXECUTED. Fallback F0: replaces the binary-input membership functions (inputs 2 and 5) by the crisp
% trapezoids and each constant by the matching weighted average. For inputs in {0,1} predictions must not change.
% The formula was tested in Python only (validation/stage5_2_matlab_fixtures_synthetic.py).
b = zeros(2, 2, 2);                        % set, value (0 or 1), binary input (cp_asym, exang)
inputs = [2 5];
for q = 1:2
    for i = 1:2
        for u = 1:2
            b(i, u, q) = evalmf(fis.Inputs(inputs(q)).MembershipFunctions(i), u - 1);
        end
    end
end
rules = fis.Rules;
A = vertcat(rules.Antecedent);
old = anfis_constants(fis);
for r = 1:numel(rules)
    same = all(A(:, [1 3 4]) == A(r, [1 3 4]), 2);
    u = A(r, 2);
    v = A(r, 5);
    w = b(A(same, 2), u, 1) .* b(A(same, 5), v, 2);
    fis.Outputs(1).MembershipFunctions(rules(r).Consequent(1)).Parameters = sum(w .* old(same)) / sum(w);
end
crisp = {[-1 -0.5 0.4 0.6], [0.4 0.6 1.5 2]};
for j = inputs
    for i = 1:2
        fis.Inputs(j).MembershipFunctions(i).Type = "trapmf";
        fis.Inputs(j).MembershipFunctions(i).Parameters = crisp{i};
    end
end
end
