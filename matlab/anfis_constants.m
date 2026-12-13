function c = anfis_constants(fis)
% NOT YET EXECUTED. Constant consequent of every rule, in rule order.
rules = fis.Rules;
mfs = fis.Outputs(1).MembershipFunctions;
c = zeros(numel(rules), 1);
for r = 1:numel(rules)
    c(r) = mfs(rules(r).Consequent(1)).Parameters(1);
end
end
