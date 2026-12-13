function R = check_inputs()
% NOT YET EXECUTED. K18: input validation before evalfis.
V = load_fixture("input_validation");
X = V{:, ["age", "cp_asym", "hr_pct", "oldpeak", "exang"]};
[valid, reasons] = validate_inputs(X);
R = result_row("K18", "accepted and rejected records equal the Python rule", ...
    pass_if(isequal(double(valid), V.valid) && isequal(reasons, V.n_reasons)), ...
    string(sum(valid)) + " accepted, " + string(sum(~valid)) + " rejected of " + string(height(V)), "identical decisions and reason counts");
p = evalfis(build_anfis("initial"), X(valid, :), quiet_options());
R = [R; result_row("K18", "accepted records (incl. +/-1000) give finite ANFIS output", pass_if(all(isfinite(p))), ...
    string(sum(isfinite(p))) + " finite of " + string(numel(p)), "all finite")];
end
