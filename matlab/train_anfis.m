function [fis, info] = train_anfis(fis0, X, y, epochs, method, stepSize)
% NOT YET EXECUTED. Hybrid ANFIS training without validation data. All settings are written explicitly.
% info: trainError and stepSize per epoch, number of "Warning:" lines, captured command-window text.
arguments
    fis0
    X (:, 5) double
    y (:, 1) double
    epochs (1, 1) double
    method (1, 1) string {mustBeMember(method, ["tunefis", "anfis"])} = "tunefis"
    stepSize (1, 1) double = 0.01
end
lastwarn('');
if method == "tunefis"
    opt = tunefisOptions('Method', "anfis");
    opt.Display = "tuningonly";
    opt.MethodOptions = set_options(opt.MethodOptions, epochs, stepSize);
    [text, fis, summary] = evalc('tunefis(fis0, [], X, y, opt)');
    info.trainError = summary.tuningOutputs.trainError;
    info.stepSize = summary.tuningOutputs.stepSize;
else
    opt = set_options(anfisOptions('InitialFIS', fis0), epochs, stepSize);
    [text, fis, trainError, steps] = evalc('anfis([X, y], opt)');
    info.trainError = trainError;
    info.stepSize = steps;
end
info.lastWarning = string(lastwarn);
info.warnings = max(count(string(text), "Warning:"), double(strlength(info.lastWarning) > 0));
info.text = string(text);
end

function o = set_options(o, epochs, stepSize)
o.EpochNumber = epochs;
o.ErrorGoal = 0;
o.InitialStepSize = stepSize;
o.StepSizeDecreaseRate = 0.9;
o.StepSizeIncreaseRate = 1.1;
o.OptimizationMethod = 1;
o.ValidationData = [];
end
