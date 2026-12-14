function fis = make_final_fis(outFile)
% Writes the final Mamdani model (all 303 Cleveland records, m = 2 from the lock file of step 5.5) as a .fis file.
% The rules are read from the stored rule table of the final-model block 0/0; nothing is learned or scored here.
% The complete rule base is checked (M6 with the real rules) before and after the file is written. The file is read only
% by the app and for figures; all scores of the project come from build_mamdani.m.
arguments
    outFile (1, 1) string = fullfile(fileparts(mfilename('fullpath')), 'models', 'heart_risk_mamdani_final.fis')
end
root = fullfile(fileparts(mfilename('fullpath')), '..');
lastwarn('');
L = jsondecode(fileread(fullfile(root, 'results', 'stage5_5', 'selection_locked.json')));
B = L.blocks([L.blocks.repeat] == 0 & [L.blocks.outer_fold] == 0);
assert(isscalar(B) && strcmp(B.models.mamdani.candidate, '2'), 'the lock file names another m for the final model');
T = readtable(fullfile(root, 'data', 'rules', 'cleveland_rule_tables.csv'), 'TextType', 'string');
T = sortrows(T(T.repeat == 0 & T.outer_fold == 0 & T.inner_fold == 0 & T.m == 2, :), 'rule');
assert(height(T) == 108 && all(T.n_train == 303) && isequal(T.rule, (1:108)'), 'final rule table is not complete');
fis = build_mamdani(T.out_mf, "min");
same_rules(fis, T);
if ~isfolder(fileparts(outFile))
    mkdir(fileparts(outFile));
end
writeFIS(fis, outFile);
back = readfis(outFile);
same_rules(back, T);
P = load_fixture("mf_parameters");
for v = [back.Inputs, back.Outputs]
    Q = P(P.variable == v.Name, :);
    assert(height(Q) == numel(v.MembershipFunctions) && isequal(v.Range, [Q.range_lo(1), Q.range_hi(1)]), 'range or number of sets changed');
    for i = 1:height(Q)
        p = [Q.p1(i), Q.p2(i), Q.p3(i), Q.p4(i)];
        assert(v.MembershipFunctions(i).Type == Q.type(i) && isequal(v.MembershipFunctions(i).Parameters, p(~isnan(p))), 'a membership function changed in the file');
    end
end
[a, b, c, d, e] = ndgrid(25:5:80, [0 1], 40:5:130, 0:0.5:6.5, [0 1]);
X = [a(:), b(:), c(:), d(:), e(:)];
gap = max(abs(evalfis(fis, X, quiet_options()) - evalfis(back, X, quiet_options())));
assert(gap == 0, 'the file gives other scores');
[text, id] = lastwarn;
assert(isempty(text), 'MATLAB warning: %s %s', id, text);
n = accumarray(T.out_mf, 1, [3 1]);
fprintf('final model: 108 rules (Low %d, Medium %d, High %d), all equal to the stored table, weight 1, AND; file and model give equal scores on %d grid points\n', n, size(X, 1));
end

function same_rules(fis, T)
r = fis.Rules;
assert(numel(r) == 108 && isequal(vertcat(r.Antecedent), T{:, ["age_mf", "cp_mf", "hr_mf", "op_mf", "ex_mf"]}) && isequal(vertcat(r.Consequent), T.out_mf) ...
    && all([r.Weight] == 1) && all([r.Connection] == 1), 'the rule base differs from the stored table');
end
