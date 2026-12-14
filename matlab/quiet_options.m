function opt = quiet_options()
% NOT YET EXECUTED. Evaluation options of the study: an input for which no rule fires is an error, never a mid-range
% score. Out-of-range inputs are counted separately (K17), so that message is switched off here.
opt = evalfisOptions('NoRuleFiredMessage', "error", 'EmptyOutputFuzzySetMessage', "error", ...
    'OutOfRangeInputValueMessage', "none");
end
