function [valid, reasons] = validate_inputs(X)
% NOT YET EXECUTED. Same rule as pipeline/data.py (validation_reasons): continuous inputs finite and |x| <= 1000,
% binary inputs exactly 0 or 1. Nothing is clipped. reasons: number of violated conditions per record.
cont = X(:, [1 3 4]);
bin = X(:, [2 5]);
reasons = sum(~(isfinite(cont) & abs(cont) <= 1000), 2) + sum(~(bin == 0 | bin == 1), 2);
valid = reasons == 0;
end
