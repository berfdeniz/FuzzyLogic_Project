function R = check_environment()
% NOT YET EXECUTED. K1: releases; also tests that warnings can be captured, which K9 depends on.
v = ver;
names = string({v.Name});
k = names == "Fuzzy Logic Toolbox";
R = result_row("K1", "MATLAB release", "INFO", version, "recorded");
if any(k)
    R = [R; result_row("K1", "Fuzzy Logic Toolbox release", "PASS", string(v(k).Version) + " " + string(v(k).Release), ...
        "installed")];
else
    R = [R; result_row("K1", "Fuzzy Logic Toolbox release", "FAIL", "not installed", "installed")];
end
lastwarn('');
text = evalc('warning(''heartrisk:probe'', ''probe warning'')');
R = [R; result_row("K1", "warnings are captured by evalc", ...
    pass_if(contains(string(text), "Warning:") && string(lastwarn) == "probe warning"), string(strtrim(text)), ...
    "text contains 'Warning:' (otherwise K9 cannot be trusted)")];
end
