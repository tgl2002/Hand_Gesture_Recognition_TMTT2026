% =========================================================================
% ANALOG CORRELATOR BATCH FEATURE EXTRACTION FOR ML DATASET  (PARALLEL)
% =========================================================================
% Speed strategy:
%   * parfor across files (embarrassingly parallel) -> uses all CPU cores
%   * hamming() window is cached per length instead of recomputed ~15k/file
% The DSP math is numerically IDENTICAL to the original serial version, so
% the resulting features match the original algorithm exactly -- only now
% the full subject list (Yi/Yi2/Yi3, Ab/Ab2/Ab3, TL/TL2/TL3) is processed.
% =========================================================================
clc; clear; close all;

fprintf("=========================================\n");
fprintf(" BATCH FEATURE EXTRACTION (CORRELATOR IC) - PARALLEL\n");
fprintf("=========================================\n");

% --- 1. DEFINE DATASET PARAMETERS ---
gestures = ["ud", "du", "lr", "rl", "bf", "fb", "rldu", "rlud", "lrdu", "lrud", "empty"];
% FIX: actual on-disk subject tokens are base/2/3 (no "1"): Yi,Yi2,Yi3 / Ab,Ab2,Ab3 / TL,TL2,TL3
persons  = ["TL_hand", "TL2_hand", "TL3_hand", ...
            "Yi_hand", "Yi2_hand", "Yi3_hand", ...
            "Ab_hand", "Ab2_hand", "Ab3_hand"];
meas_idx = ["m1", "m2", "m3", "m4", "m5"];

date_prefix = "May21";
folderPath = "/mnt/storage/WashU/RIS_Storage/WorkSpace/Tristan_Work/MATLAB_Work/HGR_final/May_2026_measurement";

% --- 1b. BUILD A FLAT TASK LIST (so parfor stays deterministic) ---
file_list = strings(0,1); g_list = strings(0,1); m_list = strings(0,1);
for g = 1:numel(gestures)
    for p = 1:numel(persons)
        for m = 1:numel(meas_idx)
            file_name = sprintf("%s_%s_%s_%s.mat", date_prefix, persons(p), gestures(g), meas_idx(m));
            full_path = fullfile(folderPath, file_name);
            if isfile(full_path)
                file_list(end+1,1) = full_path; %#ok<SAGROW>
                g_list(end+1,1)    = gestures(g);
                m_list(end+1,1)    = meas_idx(m);
            end
        end
    end
end
n_total = numel(file_list);
fprintf("Found %d existing files to process.\n", n_total);

% --- 1c. START PARALLEL POOL ---
pool = gcp('nocreate');
if isempty(pool)
    nWorkers = min(64, feature('numcores'));
    fprintf("Starting parallel pool with %d workers...\n", nWorkers);
    c = parcluster('Processes');         % local 'Processes' cluster
    if c.NumWorkers < nWorkers            % default cap is often 25
        c.NumWorkers = nWorkers;          % allowed up to 512 for Local
    end
    pool = parpool(c, nWorkers);
end
fprintf("Pool active with %d workers.\n", pool.NumWorkers);

% --- 2. PARALLEL BATCH PROCESSING ---
X_cell  = cell(n_total,1);
ok_flag = false(n_total,1);
err_msg = strings(n_total,1);

t_run = tic;
parfor i = 1:n_total
    try
        X_cell{i}  = process_correlator_mat(file_list(i));
        ok_flag(i) = true;
    catch ME
        err_msg(i) = string(ME.message);
    end
end
fprintf("Parallel extraction wall-clock: %.1f s (%.3f s/file effective)\n", toc(t_run), toc(t_run)/n_total);

% --- 2b. ASSEMBLE DATASET IN ORDER ---
X_data   = X_cell(ok_flag);
Y_labels = categorical(g_list(ok_flag));
Meas_IDs = m_list(ok_flag);
processed_count = numel(X_data);

n_fail = sum(~ok_flag);
if n_fail > 0
    fprintf("WARNING: %d files failed:\n", n_fail);
    fidx = find(~ok_flag);
    for k = 1:numel(fidx)
        fprintf("   %s : %s\n", file_list(fidx(k)), err_msg(fidx(k)));
    end
end

fprintf("\n=========================================\n");
fprintf(" PROCESSING COMPLETE! \n");
fprintf(" Successfully extracted %d / %d samples.\n", processed_count, n_total);
fprintf("=========================================\n");

% --- 3. SAVE THE DATASET ---
save('Gesture_Dataset_495samples_final.mat', 'X_data', 'Y_labels', 'Meas_IDs', 'gestures', '-v7.3');
fprintf("Dataset saved to 'Gesture_Dataset_494samples.mat'.\n");


% =========================================================================
% HELPER FUNCTION: FULL ANALOG CORRELATOR DSP PIPELINE
% (numerically identical to original; only hamming() is cached)
% =========================================================================
function Feat_Matrix = process_correlator_mat(file_path)
    % 1. Load & Parse Data
    loaded = load(file_path);
    vars = fieldnames(loaded);
    d = loaded.(vars{1});

    no_of_lags_per_channel = 40;
    skip_lags = 2;
    time_step = 5E-3; fps = 1 / time_step;
    lambda_cen = 3e8 / 6.75e9;

    lags = ones(1, 2 + (no_of_lags_per_channel * 32));
    N = floor((numel(d))/numel(lags))*numel(lags);
    chunks_a = reshape(d(1:N), numel(lags), []).';
    chunks_a = chunks_a(:, skip_lags+1:end);
    num_frames = size(chunks_a,1);

    data = struct();
    for r = 1:4
        for t = 1:4
            for s = 1:2
                idx = (t-1)*no_of_lags_per_channel*2 + (r-1)*no_of_lags_per_channel*8 + (s-1)*no_of_lags_per_channel + 1;
                data.(sprintf('t%dr%ds%d', t, r, s)) = chunks_a(:, idx : idx+no_of_lags_per_channel-1);
            end
        end
    end

    % 2. Clutter Removal
    clutter_complex = cell(4,4); alpha = 0.95;
    for t = 1:4
        for r = 1:4
            raw_sig = data.(sprintf('t%dr%ds1', t, r)) + 1j*data.(sprintf('t%dr%ds2', t, r));
            c_est = zeros(1, size(raw_sig,2)); Y_out = zeros(size(raw_sig));
            for n = 1:size(raw_sig,1)
                c_est = alpha * c_est + (1-alpha) * raw_sig(n,:);
                Y_out(n,:) = raw_sig(n,:) - c_est;
            end
            clutter_complex{t,r} = Y_out;
        end
    end

    % 3. Array Manifold
    r_plot = (0:no_of_lags_per_channel-1) * 0.15;
    p_tx_phys = lambda_cen * [0, 0, 0; 0, 0.5, 0; 0, 1, 0; 0, 1.5, 0]';
    p_rx_phys = [(0:3)*lambda_cen/(2*1.13636); zeros(1,4); zeros(1,4)];
    pos_virtual = zeros(16, 3); idx = 1;
    for t_idx = 1:4
        for r_idx = 1:4
            pos_virtual(idx, :) = (p_tx_phys(:, t_idx) + p_rx_phys(:, r_idx))'; idx = idx + 1;
        end
    end

    X_all = zeros(16, no_of_lags_per_channel, num_frames); ch = 1;
    for t_idx = 1:4
        for r_idx = 1:4
            X_all(ch, :, :) = permute(clutter_complex{t_idx, r_idx}, [3, 2, 1]); ch = ch + 1;
        end
    end

    azimuth_angles = -60:2:60; elevation_angles = -60:2:60;
    [AZ_grid, EL_grid] = meshgrid(azimuth_angles, elevation_angles);
    phase_mat = (2*pi/lambda_cen) * (pos_virtual(:,1) * (cosd(EL_grid(:)').*sind(AZ_grid(:)')) + pos_virtual(:,2) * sind(EL_grid(:)') );
    A_mat = exp(1j * phase_mat);

    % 4. MVDR + CFAR Tracking
    Master_Point_Cloud = [];
    win_size = min(31, num_frames); half_win = floor(win_size/2);
    dop_win = min(32, num_frames);  dop_half = floor(dop_win/2);
    N_fft_dop = max(64, 2^nextpow2(num_frames));
    idx_range_global = find(r_plot >= 1 & r_plot <= 3.5);

    % --- SPEED: cache hamming windows by length (identical values, computed once) ---
    ham_cache = cell(num_frames+1, 1);

    for f = 1 : num_frames
        [det_r_local, ~] = run_1D_CFAR_sub(sum(abs(X_all(:, idx_range_global, f)).^2, 1), 4, 4, 3);
        if isempty(det_r_local), continue; end
        f_start = max(1, f - half_win); f_end = min(num_frames, f + half_win);

        for i = 1:length(det_r_local)
            r_idx_global = idx_range_global(det_r_local(i));
            X_win = squeeze(X_all(:, r_idx_global, f_start:f_end));
            if size(X_win, 1) ~= 16, X_win = X_win(:).'; end

            Rxx_inv = inv((X_win * X_win') / size(X_win, 2) + 0.01 * trace((X_win * X_win') / size(X_win, 2)) * eye(16));
            W_num = Rxx_inv * A_mat; W = W_num ./ sum(conj(A_mat) .* W_num, 1);
            cube_2d = reshape(abs(W' * X_all(:, r_idx_global, f)).^2, length(elevation_angles), length(azimuth_angles));

            [det_az, ~] = run_1D_CFAR_sub(squeeze(max(cube_2d, [], 1)), 4, 3, 2);
            for j = 1:length(det_az)
                [det_el, noise_el] = run_1D_CFAR_sub(cube_2d(:, det_az(j)), 4, 3, 3);
                for k = 1:length(det_el)
                    snr_val = 10 * log10(cube_2d(det_el(k), det_az(j)) / noise_el(k));
                    if snr_val < 2, continue; end

                    dop_start = max(1, f - dop_half); dop_end = min(num_frames, f + dop_half);
                    X_dop = squeeze(X_all(:, r_idx_global, dop_start:dop_end));
                    if size(X_dop, 1) ~= 16, X_dop = X_dop(:).'; end

                    Lw = size(X_dop,2);
                    if isempty(ham_cache{Lw}), ham_cache{Lw} = hamming(Lw)'; end
                    win = ham_cache{Lw};

                    Doppler_Spectrum = fftshift(fft((W(:, sub2ind(size(cube_2d), det_el(k), det_az(j)))' * X_dop) .* win, N_fft_dop));
                    [~, peak_dop_idx] = max(abs(Doppler_Spectrum));

                    if abs((peak_dop_idx - (N_fft_dop/2 + 1)) * (lambda_cen / (2 * N_fft_dop * time_step))) > 0.8, continue; end
                    Master_Point_Cloud = [Master_Point_Cloud; r_idx_global, det_az(j), det_el(k), snr_val, peak_dop_idx, f];
                end
            end
        end
    end

    % 5. Feature Extraction
    [Feat_Matrix, ~] = extract_temporal_features(Master_Point_Cloud, num_frames, r_plot, azimuth_angles, elevation_angles, lambda_cen, fps, N_fft_dop);
end

function [det_idx, noise] = run_1D_CFAR_sub(signal, num_train, num_guard, thresh)
    signal = signal(:); N = length(signal); det_idx = []; noise = [];
    for i = 1:N
        left = []; right = [];
        if (i - num_guard - 1) >= 1, left = signal(max(1, i - num_guard - num_train) : i - num_guard - 1); end
        if (i + num_guard + 1) <= N, right = signal(i + num_guard + 1 : min(N, i + num_guard + num_train)); end
        noise_cells = [left; right];
        if isempty(noise_cells), n_lvl = mean(signal); else, n_lvl = mean(noise_cells); end
        if signal(i) > n_lvl * thresh, det_idx(end+1, 1) = i; noise(end+1, 1) = n_lvl; end
    end
end

function [feat_mat, num_frames] = extract_temporal_features(Cloud, num_frames, r_axis, az_axis, el_axis, lambda_cen, fps, N_fft)
    feat_mat = NaN(num_frames, 8);
    if isempty(Cloud), feat_mat(:) = 0; return; end
    zero_dop = (N_fft / 2) + 1; v_res = lambda_cen / (2 * N_fft * (1/fps));

    for f = 1:num_frames
        idx = find(Cloud(:, 6) == f);
        if isempty(idx), feat_mat(f, 8) = 0; continue; end
        r_phys = r_axis(Cloud(idx, 1))'; az_phys = az_axis(Cloud(idx, 2))'; el_phys = el_axis(Cloud(idx, 3))';
        snr_db = Cloud(idx, 4); dop_vel = (Cloud(idx, 5) - zero_dop) * v_res; lin_pwr = 10.^(snr_db / 10);

        valid_power_idx = find(lin_pwr >= 0.1 * max(lin_pwr));

        % --- 1. Spatial Bounding Box (Elevation & Azimuth) ---
        valid_el = abs(el_phys(valid_power_idx)) <= 25;
        valid_az = abs(az_phys(valid_power_idx)) <= 60;

        % --- 2. Velocity Bandpass Filter ---
        valid_vel = abs(dop_vel(valid_power_idx)) >= 0.05 & abs(dop_vel(valid_power_idx)) <= 0.8;

        % --- 3. Combine All Filters ---
        top_idx = valid_power_idx(valid_el & valid_az & valid_vel);

        if isempty(top_idx), [~, top_idx] = max(lin_pwr); end

        tot_pwr = sum(lin_pwr(top_idx));
        feat_mat(f, 1) = (sum(r_phys(top_idx)  .* lin_pwr(top_idx)) / tot_pwr) / 5.0;
        feat_mat(f, 2) = (sum(az_phys(top_idx) .* lin_pwr(top_idx)) / tot_pwr) / 60.0;
        feat_mat(f, 3) = (sum(el_phys(top_idx) .* lin_pwr(top_idx)) / tot_pwr) / 60.0;
        feat_mat(f, 4) = mean(dop_vel) / 2.0;
        feat_mat(f, 7) = mean(snr_db) / 20.0;
        feat_mat(f, 8) = length(top_idx) / 50.0;
    end

    feat_mat = fillmissing(feat_mat, 'previous'); feat_mat = fillmissing(feat_mat, 'next'); feat_mat(isnan(feat_mat)) = 0;
    feat_mat = movmean(movmedian(feat_mat, 5, 1), 15, 1);
    feat_mat(2:end, 5) = diff(feat_mat(:, 2)) * 10; feat_mat(2:end, 6) = diff(feat_mat(:, 3)) * 10;
    feat_mat(1, 5:6) = feat_mat(2, 5:6);
end
