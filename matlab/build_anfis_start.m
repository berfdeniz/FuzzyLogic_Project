function fis = build_anfis_start(k)
% Stage 5.4: untrained ANFIS with the frozen starting point k of data/freeze/anfis_starts.csv (0 = main analysis).
here = fileparts(mfilename('fullpath'));
S = readtable(fullfile(here, '..', 'data', 'freeze', 'anfis_starts.csv'), 'TextType', 'string');
S = S(S.start == k, :);
assert(height(S) == 6, 'unknown start');
fis = build_anfis("initial");
for r = 1:6
    j = find([fis.Inputs.Name] == S.variable(r));
    fis.Inputs(j).MembershipFunctions(S.mf(r)).Parameters = [S.a(r), S.b(r), S.c(r)];
end
end
