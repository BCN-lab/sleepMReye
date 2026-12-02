%% Batch fMRI artifact removal for BIDS EEG dataset
%
% Removes gradient (GA) and ballistocardiogram (BCG) artifacts from
% concurrently-recorded EEG using the amri_eegfmri_toolbox.
%
% Pipeline per run:
%   1) pop_loadbv       - load BrainVision .vhdr/.vmrk/.eeg
%   2) amri_eeg_gac     - gradient artifact correction (PCA / R128 triggers)
%   3) amri_eeg_rpeak   - R-peak detection on ECG, insert 'R' markers
%   4) pop_select       - drop ECG/EOG before ICA-based BCG removal
%   5) amri_eeg_cbc     - ballistocardiogram correction (ICA-PCA)
%   6) pop_saveset      - write cleaned .set/.fdt to derivatives/
%
% Outputs go to:
%   <bids_root>/derivatives/amri_eegfmri/sub-XX/sub-XX_task-<t>_run-<r>_desc-gacbcg_eeg.set

%% ---- USER PATHS ----------------------------------------------------------
toolbox_dir = '/Users/zach/Downloads/amri_eegfmri_toolbox';
eeglab_dir  = '~/bin/eeglab';
bids_root   = '/Users/zach/2025_RA/matthias/sleepMReye/eeg';
deriv_root  = '/Users/zach/2025_RA/matthias/bids_sleepmreye/derivatives/amri_eegfmri';
% Subject selection: set to '' or {} to run all, or e.g. 'sub-01' or {'sub-01','sub-03'}
run_subjects = 'sub-15';


% Acquisition parameters
opts.trigger_name = 'R128';     % BrainProducts volume trigger
opts.trigger_type = 'volume';   % per-volume GAC; sufficient for EOG (only target)
opts.correctby    = 'volume';
opts.downsample   = 250;        % Hz, output sampling rate after GAC
opts.ecg_channel  = 'ECG';
opts.nonscalp     = {'ECG'};    % drop ECG before BCG (keep EOG so it gets BCG-cleaned)

%% ---- SETUP --------------------------------------------------------------
addpath(genpath(toolbox_dir));
if ~isempty(eeglab_dir)
    addpath(genpath(eeglab_dir));
end
if ~exist('pop_loadbv','file')
    error(['pop_loadbv not found. Add EEGLAB (with the bva-io plugin) ' ...
           'to your path via the eeglab_dir variable.']);
end
eeglab nogui;

if ~exist(deriv_root,'dir'); mkdir(deriv_root); end


%% ------ TEST ------
  % 
  % EEG = pop_loadbv('/Users/zach/2025_RA/matthias/sleepMReye/eeg/sub-01', ...
  %                  'sub-01_task-sleep_run-1_eeg.vhdr');
  % 
  % % Check that R128 markers actually came through as event.type
  % unique({EEG.event.type})        % expect 'R128' to appear
  % sum(strcmp({EEG.event.type},'R128'))   % expect hundreds
  % 
  % % Run GAC alone
  %  EEG_gac = amri_eeg_gac(EEG, 'trigger.name','R128', ...
  %                             'trigger.type','volume', ...
  %                             'correctby','volume', ...
  %                             'downsample',250, 'verbose',1);
  % 
  %              % 3) Pull ECG (post-GAC) and detect R peaks
  %           ECG = pop_select(EEG_gac, 'channel', {opts.ecg_channel});
  %           EEG_gac_r = amri_eeg_rpeak(EEG_gac, ECG);
  % 
  %           % 4) Drop non-scalp channels before ICA-based BCG removal
  %           EEG_scalp = pop_select(EEG_gac_r, 'nochannel', opts.nonscalp);
  % 
  %           % 5) Ballistocardiogram correction
  %           EEG_clean = amri_eeg_cbc(EEG_scalp, ECG);
  %           EEG_clean.setname = [base '_gacbcg'];
  % 
  %           % 6) Save cleaned dataset
  %           pop_saveset(EEG_clean, 'filename', 'test', 'filepath', fullfile(deriv_root, 'sub-01'));

%% ---- DISCOVER RUNS ------------------------------------------------------
sub_dirs = dir(fullfile(bids_root,'sub-*'));
sub_dirs = sub_dirs([sub_dirs.isdir]);

if ~isempty(run_subjects)
    if ischar(run_subjects); run_subjects = {run_subjects}; end
    sub_dirs = sub_dirs(ismember({sub_dirs.name}, run_subjects));
    if isempty(sub_dirs)
        error('No subjects under %s match: %s', bids_root, strjoin(run_subjects, ', '));
    end
end

fprintf('Found %d subjects under %s\n', numel(sub_dirs), bids_root);

log_path = fullfile(deriv_root, sprintf('processing_log_%s.txt', ...
                    datestr(now,'yyyymmdd_HHMMSS')));

%% ---- MAIN LOOP ----------------------------------------------------------
flog = fopen(log_path,'w');

for s = 1:numel(sub_dirs)
    sub = sub_dirs(s).name;
    sub_in  = fullfile(bids_root, sub);
    sub_out = fullfile(deriv_root, sub);
    if ~exist(sub_out,'dir'); mkdir(sub_out); end

    vhdrs = dir(fullfile(sub_in,'*_eeg.vhdr'));
    fprintf('\n=== %s : %d run(s) ===\n', sub, numel(vhdrs));

    for r = 1:numel(vhdrs)
        vhdr_name = vhdrs(r).name;
        [~, base] = fileparts(vhdr_name);
        out_set = [base '_desc-gacbcg_eeg.set'];
        out_path = fullfile(sub_out, out_set);

        if contains(vhdr_name, 'rest')
            fprintf('  skip (rest): %s\n', vhdr_name);
            continue;
        end

        if exist(out_path,'file')
            fprintf('  skip (exists): %s\n', out_set);
            continue;
        end

        fprintf('  -> %s\n', vhdr_name);
        t0 = tic;
        try
            % 1) Load BrainVision
            EEG = pop_loadbv(sub_in, vhdr_name);
            EEG.setname = base;

            % 2b) Gradient artifact correction (per-slice)
            EEG_gac = amri_eeg_gac(EEG, ...
              'trigger.name', opts.trigger_name, ...
              'trigger.type', opts.trigger_type, ...
              'correctby',    opts.correctby, ...
              'downsample',   opts.downsample, ...
              'verbose',      1);

            % 3) Pull ECG (post-GAC) and detect R peaks
            ECG = pop_select(EEG_gac, 'channel', {opts.ecg_channel});
            EEG_gac_r = amri_eeg_rpeak(EEG_gac, ECG);

            % 4) Drop non-scalp channels before ICA-based BCG removal
            EEG_scalp = pop_select(EEG_gac_r, 'nochannel', opts.nonscalp);

            % 5) Ballistocardiogram correction
            EEG_clean = amri_eeg_cbc(EEG_scalp, ECG);
            EEG_clean.setname = [base '_gacbcg'];

            % 6) Save cleaned dataset
            pop_saveset(EEG_clean, 'filename', out_set, 'filepath', sub_out);

            msg = sprintf('OK  %s (%.1fs)', vhdr_name, toc(t0));
        catch ME
            msg = sprintf('FAIL %s : %s', vhdr_name, ME.message);
            fprintf(2,'    %s\n', msg);
            for k = 1:numel(ME.stack)
                trace = sprintf('      at %s (line %d)', ...
                    ME.stack(k).name, ME.stack(k).line);
                fprintf(2, '%s\n', trace);
                fprintf(flog, '%s\t%s\n', datestr(now,31), trace);
            end
        end
        fprintf(flog, '%s\t%s\n', datestr(now,31), msg);
    end
end

fclose(flog);
fprintf('\nDone. Cleaned files under %s\nLog: %s\n', deriv_root, log_path);
