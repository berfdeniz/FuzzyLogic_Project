function [N, W] = firing_matrix(fis, X)
% NOT YET EXECUTED. Rule firing strengths from evalfis (W) and their normalised form (N).
% evalfis returns intermediate results only for the last input row, so it is called once per record.
opt = quiet_options();
W = zeros(size(X, 1), numel(fis.Rules));
for i = 1:size(X, 1)
    [~, ~, ~, ~, w] = evalfis(fis, X(i, :), opt);
    W(i, :) = w(:)';
end
N = W ./ sum(W, 2);
end
