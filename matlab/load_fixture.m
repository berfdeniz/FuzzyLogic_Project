function T = load_fixture(name, textColumns)
% NOT YET EXECUTED. Reads one synthetic fixture (matlab/fixtures/<name>.csv) as a table; text columns are strings.
% textColumns (optional): columns that must be read as text even if they look numeric.
here = fileparts(mfilename('fullpath'));
file = fullfile(here, 'fixtures', char(name + ".csv"));
opts = detectImportOptions(file, 'Delimiter', ',', 'TextType', 'string');
if nargin > 1
    opts = setvartype(opts, textColumns, 'string');
end
T = readtable(file, opts);
end
