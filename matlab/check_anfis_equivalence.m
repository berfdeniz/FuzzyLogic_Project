function R = check_anfis_equivalence()
% NOT YET EXECUTED. K16 and K17: evalfis against Python with identical parameters, and coverage of the input space.
points = load_fixture("points");
E = load_fixture("anfis_expected");
X = points{:, ["age", "cp_asym", "hr_pct", "oldpeak", "exang"]};
opt = quiet_options();
R = table();
for s = ["initial", "moved", "binary_gbell"]
    f = build_anfis(s);
    e = sortrows(E(E.set_id == s, :), 'point');
    d = max(abs(evalfis(f, X, opt) - e.output));
    R = [R; result_row("K16", "parameter set " + s, pass_if(d <= 1e-6), compose("%.3e", d), "max |MATLAB - Python| <= 1e-6")]; %#ok<AGROW>
end
f = build_anfis("initial");
lo = [25 0 40 0 0];
hi = [80 1 130 6.5 1];
C = zeros(0, 5);
for j = [1 3 4]
    w = hi(j) - lo(j);
    vals = [lo(j) - 0.5 * w, lo(j) - eps(lo(j)), lo(j), lo(j) + eps(lo(j)), hi(j) - eps(hi(j)), hi(j), hi(j) + eps(hi(j)), hi(j) + 0.5 * w];
    for v = vals
        for cp = 0:1
            for ex = 0:1
                for other = [0.1 0.5 0.9]
                    x = lo + other * (hi - lo);
                    x(2) = cp;
                    x(5) = ex;
                    x(j) = v;
                    C(end + 1, :) = x; %#ok<AGROW>
                end
            end
        end
    end
end
[~, W] = firing_matrix(f, C);
p = evalfis(f, C, opt);
R = [R; result_row("K17", "range limits, +/-1 ulp and 50% outside: finite output and some rule fires", ...
    pass_if(all(isfinite(p)) && min(sum(W, 2)) > 0), ...
    compose("%d points, NaN/Inf %d, smallest total firing %.3e", size(C, 1), sum(~isfinite(p)), min(sum(W, 2))), "0 NaN/Inf; > 0")];
text = evalc('evalfis(f, C);');
R = [R; result_row("K17", "out-of-range warnings with default options", "INFO", string(count(string(text), "Warning:")), "recorded")];
end
