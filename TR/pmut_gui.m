function pmut_gui
% PMUT_GUI  Simple window for the PMUT photoacoustic pipeline:
%   pick a raw dataset folder, set the options, click Go.
%
%   Steps (same as process_dataset.m):
%     1) average frames by MUX   (PA_average_dataset)
%     2) map & merge to 61 ch    (PA_map_and_merge)
%     3) 3D reconstruction       (Python: TR_Recon_Package_*/TRHexArray3D_gpu.py)
%     4) view: MATLAB quick 3D (quick_3D_visualization, default), 3D Slicer, or none
%
%   Steps 1-2 are skipped if Processed\<name>_PMUT_61_channels_64.mat already exists;
%   tick "Redo averaging + map & merge" to rebuild it from the raw data.
%
%   Put this file next to PA_average_dataset.m, PA_map_and_merge.m and quick_3D_visualization.m,
%   then type  pmut_gui  in the Command Window (or click Run).

here = fileparts(mfilename('fullpath'));
addpath(here);                                   % so the PA_*.m / quick_3D functions are found

%% ---------------- layout ----------------
fig = uifigure('Name', 'PMUT reconstruction', 'Position', [100 100 640 600]);
g = uigridlayout(fig, [9 3]);
g.ColumnWidth = {200, '1x', 90};
g.RowHeight   = {30, 30, 30, 30, 30, 30, 30, 40, '1x'};

% 1) dataset folder
uilabel(g, 'Text', 'Raw dataset folder');
dsEdit = uieditfield(g, 'text', 'Placeholder', 'e.g. D:\Data_09252026\pmut_#46_hair_1');
uibutton(g, 'Text', 'Browse...', 'ButtonPushedFcn', @(~,~) browse());

% 2) frames per MUX
uilabel(g, 'Text', 'Frames averaged per MUX');
avgEdit = uieditfield(g, 'numeric', 'Value', 400, 'Limits', [1 Inf], 'RoundFractionalValues', 'on');
uilabel(g, 'Text', '');

% 3) time zero
uilabel(g, 'Text', 'Time zero row (blank = 96)');
t0Edit = uieditfield(g, 'text', 'Value', '', 'Placeholder', 'Python row, e.g. 96 (= MATLAB row 97)');
uilabel(g, 'Text', '');

% 4) backend
uilabel(g, 'Text', 'Reconstruction backend');
beDrop = uidropdown(g, 'Items', {'auto', 'gpu', 'cpu'}, 'Value', 'auto');
uilabel(g, 'Text', '');

% 5) viewer
uilabel(g, 'Text', 'Show result in');
viewDrop = uidropdown(g, 'Items', {'MATLAB (quick 3D)', '3D Slicer', 'None'}, ...
                      'Value', 'MATLAB (quick 3D)');
uilabel(g, 'Text', '');

% 6) array coordinates for the reconstruction and the quick 3D view: every hex61_*.mat next to this file
cf = dir(fullfile(here, 'hex61_*.mat'));
coordItems = {cf.name};
if isempty(coordItems), coordItems = {'(no hex61_*.mat found)'}; end
coordDefault = coordItems{1};
k2 = find(contains(coordItems, '2mm'), 1);           % prefer the 2 mm array if present
if ~isempty(k2), coordDefault = coordItems{k2}; end
uilabel(g, 'Text', 'Array coordinates');
coordDrop = uidropdown(g, 'Items', coordItems, 'Value', coordDefault);
uilabel(g, 'Text', '');

% 7) redo steps 1-2
uilabel(g, 'Text', '');
reBox = uicheckbox(g, 'Value', false, ...
    'Text', 'Redo averaging + map & merge even if a processed file exists');
reBox.Layout.Column = [2 3];

% 8) Go
uilabel(g, 'Text', '');
goBtn = uibutton(g, 'Text', 'Go', 'FontWeight', 'bold', 'ButtonPushedFcn', @(~,~) go());
uilabel(g, 'Text', '');

% 9) log
logArea = uitextarea(g, 'Editable', 'off', 'FontName', 'Consolas', 'Value', {''});
logArea.Layout.Column = [1 3];

%% ---------------- callbacks ----------------
    function browse()
        d = uigetdir(pwd, 'Pick the raw dataset folder');
        figure(fig);                              % bring the window back to the front
        if ~isequal(d, 0), dsEdit.Value = d; end
    end

    function go()
        goBtn.Enable = 'off';
        logArea.Value = {''};
        try
            run_pipeline();
        catch err
            logmsg('ERROR: %s', err.message);
            uialert(fig, err.message, 'Reconstruction failed');
        end
        goBtn.Enable = 'on';
    end

    function logmsg(fmt, varargin)
        lines = splitlines(string(sprintf(fmt, varargin{:})));
        logArea.Value = [logArea.Value; cellstr(lines)];
        try, scroll(logArea, 'bottom'); catch, end   % older MATLAB versions: no scroll
        drawnow;
    end

    function run_pipeline()
        datasetDir = strtrim(dsEdit.Value);
        assert(~isempty(datasetDir) && isfolder(datasetDir), 'Pick a dataset folder first.');
        [~, name] = fileparts(datasetDir);
        outDir = fullfile(here, 'Processed');
        if ~isfolder(outDir), mkdir(outDir); end

        [pythonExe, reconScript] = find_tools(here);
        logmsg('Dataset: %s', name);
        logmsg('Python:  %s', pythonExe);
        logmsg('Script:  %s', reconScript);

        t0 = strtrim(t0Edit.Value);
        if ~isempty(t0)
            assert(~isnan(str2double(t0)), 'Time zero row must be a whole number (or blank).');
        end
        coordsFile = fullfile(here, coordDrop.Value);          % same file for reconstruction and quick 3D
        assert(isfile(coordsFile), 'Coordinates file not found: %s', coordsFile);
        logmsg('Coords:  %s', coordsFile);

        % ---- steps 1-2: skipped if the processed file exists, unless "Redo" is ticked ----
        mergedFile = fullfile(outDir, [name '_PMUT_61_channels_64.mat']);
        if isfile(mergedFile) && ~reBox.Value
            logmsg('1-2/3  Using existing processed file (tick "Redo" to rebuild it):\n       %s', mergedFile);
        else
            logmsg('1/3  Averaging (%d frames per MUX)...', avgEdit.Value);
            tic; avgFile = PA_average_dataset(datasetDir, avgEdit.Value, outDir);
            logmsg('     done in %.1f s', toc);
            logmsg('2/3  Mapping and merging to 61 channels...');
            tic; mergedFile = PA_map_and_merge(avgFile, outDir);
            logmsg('     done in %.1f s', toc);
        end

        % ---- step 3: Python reconstruction ----
        opts = sprintf(' --backend %s --coords "%s"', beDrop.Value, coordsFile);
        if ~isempty(t0), opts = [opts ' --t0-row ' t0]; end
        if ~strcmp(viewDrop.Value, '3D Slicer'), opts = [opts ' --no-slicer']; end

        % start the command with "cd" (not a quote) so Windows cmd.exe keeps all the quotes intact
        scriptDir = fileparts(reconScript);
        if ispc, cdCmd = 'cd /d'; else, cdCmd = 'cd'; end
        cmd = sprintf('%s "%s" && "%s" "%s" --data "%s"%s', ...
                      cdCmd, scriptDir, pythonExe, reconScript, mergedFile, opts);

        logmsg('3/3  Reconstructing...');
        logmsg('> %s', cmd);
        tic; [status, out] = system(cmd);
        logmsg('%s', out);
        if status ~= 0
            error('Python exited with code %d - see the log above.', status);
        end
        logmsg('     done in %.1f s', toc);

        % ---- step 4: MATLAB quick 3D view (default) ----
        if strcmp(viewDrop.Value, 'MATLAB (quick 3D)')
            q = struct();
            if isempty(t0), q.zero = 97; else, q.zero = str2double(t0) + 1; end   % Python row -> MATLAB row
            q.coordsFile = coordsFile;
            logmsg('Quick 3D view (zero = MATLAB row %d, coordinates %s)...', q.zero, coordDrop.Value);
            msg = evalc('quick_3D_visualization(mergedFile, q);');   % capture its printout for the log
            logmsg('%s', strtrim(msg));
        end
        logmsg('Done: %s', name);
    end
end

%% ---------------- helpers ----------------
function [pythonExe, reconScript] = find_tools(here)
% Reconstruction script: newest TR_Recon_Package_* next to this file or inside TR\
cands = [dir(fullfile(here, 'TR_Recon_Package_*')); dir(fullfile(here, 'TR', 'TR_Recon_Package_*'))];
cands = cands([cands.isdir]);
reconScript = '';
if ~isempty(cands)
    [~, k] = sort({cands.name});                 % ..._V1 < ..._V2 < ...
    for c = fliplr(k)
        f = fullfile(cands(c).folder, cands(c).name, 'TRHexArray3D_gpu.py');
        if isfile(f), reconScript = f; break; end
    end
end
assert(~isempty(reconScript), 'No TR_Recon_Package_* folder found next to %s', here);

% Python: a venv in this folder or up to two levels above; on a Mac, fall back to common installs
if ispc, venvExe = fullfile('venv', 'Scripts', 'python.exe');
else,    venvExe = fullfile('venv', 'bin', 'python3'); end
pythonExe = '';
d = here;
for k = 1:3
    if isfile(fullfile(d, venvExe)), pythonExe = fullfile(d, venvExe); break; end
    d = fileparts(d);
end
if isempty(pythonExe) && ~ispc
    for c = {'/Library/Frameworks/Python.framework/Versions/Current/bin/python3', ...
             '/opt/homebrew/bin/python3', '/usr/local/bin/python3'}
        if isfile(c{1}), pythonExe = c{1}; break; end
    end
end
assert(~isempty(pythonExe), 'Python not found - set up the venv (see README).');
end
