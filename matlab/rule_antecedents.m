function A = rule_antecedents(n)
% NOT YET EXECUTED. All combinations of membership-function indices, first input slowest (same order as Python).
A = zeros(prod(n), numel(n));
rep = 1;
for j = numel(n):-1:1
    A(:, j) = repmat(repelem((1:n(j))', rep), prod(n) / (rep * n(j)), 1);
    rep = rep * n(j);
end
end
