function R = result_row(id, item, status, value, criterion)
% NOT YET EXECUTED. One line of the result table. status: PASS, FAIL, INFO (recorded only), MANUAL or NOT RUN.
R = table(string(id), string(item), string(status), string(value), string(criterion), ...
    'VariableNames', {'id', 'item', 'status', 'value', 'criterion'});
end
