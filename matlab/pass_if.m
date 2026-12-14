function s = pass_if(tf)
% NOT YET EXECUTED. Converts a logical scalar to PASS or FAIL.
if isscalar(tf) && tf
    s = "PASS";
else
    s = "FAIL";
end
end
