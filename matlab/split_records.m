function [trainLines, evalLines] = split_records(F, r, k, j)
% NOT YET EXECUTED. Record identifiers of one split. j = 0: outer training set and outer test fold;
% j > 0: outer training set without inner fold j, and inner fold j.
G = F(F.repeat == r & F.outer_fold == k, :);
isTrain = G.set == "train";
if j == 0
    trainLines = G.line(isTrain);
    evalLines = G.line(~isTrain);
else
    trainLines = G.line(isTrain & G.inner_fold ~= j);
    evalLines = G.line(isTrain & G.inner_fold == j);
end
end
