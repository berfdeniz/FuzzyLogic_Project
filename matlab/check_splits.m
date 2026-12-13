function R = check_splits()
% NOT YET EXECUTED. P1: rebuilds the 306 splits from the saved fold plan and compares them with the Python lists.
% Only record identifiers are read. No fold is created.
here = fileparts(mfilename('fullpath'));
F = readtable(fullfile(here, '..', 'data', 'splits', 'cleveland_nested_cv_folds.csv'), 'TextType', 'string');
S = load_fixture("split_lines", {'train_lines', 'eval_lines'});
same = 0;
for i = 1:height(S)
    [tr, ev] = split_records(F, S.repeat(i), S.outer_fold(i), S.inner_fold(i));
    same = same + (isequal(sort(tr), to_numbers(S.train_lines(i))) && isequal(sort(ev), to_numbers(S.eval_lines(i))));
end
R = result_row("P1", "splits rebuilt from the fold plan", pass_if(same == 306 && height(S) == 306), ...
    string(same) + " of " + string(height(S)) + " identical", "306 of 306 identical");
end

function x = to_numbers(s)
if s == "none"
    x = zeros(0, 1);
else
    x = str2double(split(strtrim(s)));
end
end
