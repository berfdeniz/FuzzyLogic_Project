function make_anfis_starts()
% Stage 5.4: writes the 20 perturbed ANFIS starting points of the start-sensitivity analysis once, before any
% real-data result exists. No data set is needed to create them. start 0 = main analysis (unperturbed).
% Same rule and random stream as check K12: a * (1 + u1), c + a * u2, u1 and u2 uniform in [-0.1, 0.1], b unchanged.
% The binary-input functions and the starting constants are not perturbed. An existing file is never overwritten.
here = fileparts(mfilename('fullpath'));
file = fullfile(here, '..', 'data', 'freeze', 'anfis_starts.csv');
fis0 = build_anfis("initial");
names = ["age", "cp_asym", "hr_pct", "oldpeak", "exang"];
text = "start,variable,mf,a,b,c" + newline;
rng(20261205, 'twister');
for k = 0:20
    for j = [1 3 4]
        for i = 1:2
            p = fis0.Inputs(j).MembershipFunctions(i).Parameters;
            if k > 0
                u = 0.1 * (2 * rand(1, 2) - 1);
                p = [p(1) * (1 + u(1)), p(2), p(3) + p(1) * u(2)];
            end
            text = text + sprintf('%d,%s,%d,%.17g,%.17g,%.17g\n', k, names(j), i, p);
        end
    end
end
if isfile(file)
    assert(string(fileread(file)) == text, 'anfis_starts.csv exists with different content');
    fprintf('anfis_starts.csv: unchanged\n');
else
    fid = fopen(file, 'w');
    fprintf(fid, '%s', text);
    fclose(fid);
    fprintf('anfis_starts.csv: written\n');
end

% Synthetic check: the file reproduces the 20 starts of the K19 impact analysis.
D = load_fixture("anfis_data");
v = ["age", "cp_asym", "hr_pct", "oldpeak", "exang"];
X = D{D.dataset == "n303", v};
y = D.y(D.dataset == "n303");
T = D{D.dataset == "test", v};
E = readtable(fullfile(here, 'results', 'k19_impact_starts.csv'), 'TextType', 'string');
p0 = 100 * evalfis(train_anfis(build_anfis_start(0), X, y, 10), T, quiet_options());
d = zeros(20, 1);
for k = 1:20
    d(k) = max(abs(100 * evalfis(train_anfis(build_anfis_start(k), X, y, 10), T, quiet_options()) - p0));
end
fprintf('synthetic check: largest difference from the recorded maximum changes %.2e\n', max(abs(d - E.max_diff(1:20))));
assert(max(abs(d - E.max_diff(1:20))) < 1e-9);
end
