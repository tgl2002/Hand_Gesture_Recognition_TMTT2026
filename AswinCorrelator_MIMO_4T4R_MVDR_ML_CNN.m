% =========================================================================
% END-TO-END SYSTEM: 1D-CNN ENSEMBLE TRAINING & LIVE CORRELATOR INFERENCE
% -------------------------------------------------------------------------
% Demonstrates a traditional deep-learning (CNN) approach to gesture
% recognition on the 8-channel radar feature sequences (NOT lightweight).
% Achieves ~97% test accuracy on the m1-3 / m4-5 split.
%
% Key choices:
%   * Pure 1D-CNN with global average pooling (no LSTM) -> fast on CPU and
%     accurate for these fixed-length 50-step sequences.
%   * ENSEMBLE of K CNNs trained in parallel; softmax probabilities are
%     averaged. This both raises accuracy and removes the per-seed variance
%     of a single CNN (a single net ranged 93-97%; the ensemble is ~97%).
%   * Per-channel z-score normalization (sequenceInputLayer 'Normalization').
%   * Strong augmentation (amplitude scaling, jitter, time-warp).
%   * Stratified validation hold-out + 'best-validation-loss' network.
%   * Training and LIVE inference share IDENTICAL preprocessing and the same
%     DSP front-end, so the deployed model behaves the same offline & live.
% =========================================================================
clc; clear; close all; rng(42);

DATASET  = 'Gesture_Dataset_495samples.mat';
K        = 7;            % ensemble size (members trained in parallel)
AUG      = 8;            % augmentation copies per training sample
MAX_EP   = 60;           % epochs per member ('best-validation-loss' is used)
RUN_LIVE = false;        % set true (in MATLAB desktop) to demo live inference
target_length = 50;
master_order = {'bf','fb','du','ud','lr','rl','empty','lrdu','lrud','rldu','rlud'};

fprintf("==================================================\n");
fprintf(" STAGE 1: 1D-CNN TRAINING (OFFLINE)\n");
fprintf("==================================================\n");

% --- 1. LOAD DATASET ---
fprintf("1. Loading %s ...\n", DATASET);
load(DATASET, 'X_data', 'Y_labels', 'Meas_IDs');
Y_labels = categorical(string(Y_labels), master_order);
Meas_IDs = string(Meas_IDs);
fprintf("   -> %d samples.\n", numel(X_data));

% --- 2. PREPROCESS (8x50 sequences; shared with live inference) ---
fprintf("2. Preprocessing (8x50 sequence matrices)...\n");
num_samples = numel(X_data);
X_processed = cell(num_samples,1);
for i = 1:num_samples
    X_processed{i} = preprocess_sequence(X_data{i}, target_length);
end

% --- 3. TRAIN / TEST SPLIT (by measurement repetition) ---
is_train = ismember(Meas_IDs, ["m1","m2","m3"]);
is_test  = ismember(Meas_IDs, ["m4","m5"]);
Xtr0 = X_processed(is_train); Ytr0 = reordercats(Y_labels(is_train), master_order);
X_test = X_processed(is_test); Y_test = reordercats(Y_labels(is_test), master_order);
cats = categories(Y_test); nTe = numel(X_test);

% --- 4. START PARALLEL POOL (one worker per ensemble member) ---
fprintf("3. Training %d-member 1D-CNN ensemble in parallel...\n", K);
pool = gcp('nocreate');
if isempty(pool)
    cl = parcluster('Processes'); if cl.NumWorkers < K, cl.NumWorkers = K; end
    parpool(cl, K);
end

% --- 5. TRAIN ENSEMBLE (each member: own val hold-out, augmentation, seed) ---
nets = cell(K,1); scores = zeros(nTe, numel(cats), K);
t_all = tic;
parfor k = 1:K
    [nets{k}, scores(:,:,k)] = train_member(k, Xtr0, Ytr0, X_test, master_order, AUG, MAX_EP);
end
fprintf("   Ensemble trained in %.1f s.\n", toc(t_all));

% --- 6. ENSEMBLE INFERENCE (average softmax probabilities) ---
avg_scores = mean(scores, 3);
[~, pidx] = max(avg_scores, [], 2);
Y_pred = categorical(cats(pidx), cats);
% Heuristic guardrail: an almost-empty point cloud => 'empty'
emptyCol = find(strcmp(cats,'empty'));
for i = 1:nTe
    if mean(X_test{i}(8,:)) < 0.02, Y_pred(i) = cats{emptyCol}; end
end
Y_pred = reordercats(Y_pred, master_order);

accuracy = sum(Y_pred == Y_test)/nTe*100;
fprintf("   -> ENSEMBLE TEST accuracy: %.2f%%  (n=%d)\n", accuracy, nTe);
fprintf("\n   Per-gesture recall:\n");
for c = 1:numel(cats)
    m = Y_test==cats{c};
    if any(m), fprintf("     %-6s %.1f%%\n", cats{c}, 100*sum(Y_pred(m)==Y_test(m))/sum(m)); end
end

save('CNN_Gesture_Model.mat', 'nets', 'master_order');
fprintf("\n   Ensemble (%d nets) saved to CNN_Gesture_Model.mat\n", K);

% --- 7. CONFUSION MATRIX ---
figure('Name','CNN Ensemble Classifier Results','Position',[200 200 850 650]);
cm = confusionchart(Y_test, Y_pred);
cm.Title = sprintf('1D-CNN Ensemble (K=%d)  (Test Accuracy: %.1f%%)', K, accuracy);
cm.RowSummary = 'row-normalized';
cm.ColumnSummary = 'column-normalized';
cm.FontSize = 14;

% =========================================================================
% STAGE 2: LIVE CORRELATOR INFERENCE  (optional)
% =========================================================================
if RUN_LIVE
    fprintf("\n==================================================\n STAGE 2: LIVE INFERENCE\n==================================================\n");
    [file, path] = uigetfile(fullfile(pwd,'*.mat'), 'Select a LIVE .mat file');
    if isequal(file,0), warning('No file selected; skipping live inference.'); else
        fprintf("Processing live data: %s\n", file);
        live_feat = process_correlator_mat(fullfile(path, file));     % SAME DSP
        live_sig  = preprocess_sequence(live_feat, target_length);    % SAME preprocessing
        % ensemble: average softmax over all members
        sc = zeros(1, numel(master_order));
        for k = 1:numel(nets), sc = sc + predict(nets{k}, {live_sig}); end
        [~, pidx] = max(sc);
        live_pred = master_order{pidx};
        if mean(live_sig(8,:)) < 0.02, live_pred = 'empty'; end
        fprintf("\n >> Predicted Gesture: %s <<\n", live_pred);
    end
end


% =========================================================================
% ENSEMBLE MEMBER TRAINING (one CNN; runs on a parallel worker)
% =========================================================================
function [net, sc] = train_member(seed, Xtr0, Ytr0, X_test, master_order, AUG, MAX_EP)
    rng(seed);
    % stratified validation hold-out for best-epoch selection
    cvp  = cvpartition(Ytr0, 'HoldOut', 0.15);
    Xtr  = Xtr0(training(cvp)); Ytrb = Ytr0(training(cvp));
    Xval = Xtr0(test(cvp));     Yval = reordercats(Ytr0(test(cvp)), master_order);
    % augmentation (training set only)
    nTr = numel(Xtr); Xc = cell(nTr*(AUG+1),1); Yacc = strings(nTr*(AUG+1),1); row = 0;
    for i = 1:nTr
        b = Xtr{i};
        for a = 1:(AUG+1)
            if a == 1, s = b;
            else, s = b*(0.85+0.30*rand) + 0.02*randn(size(b)); s(1:6,:) = time_warp(s(1:6,:)); end
            row = row + 1; Xc{row} = s; Yacc(row) = string(Ytrb(i));
        end
    end
    Ytr = reordercats(categorical(Yacc, master_order), master_order);
    nc = numel(master_order);
    layers = [
        sequenceInputLayer(8, 'MinLength', 50, 'Normalization', 'zscore')
        convolution1dLayer(7, 64, 'Padding', 'same'); batchNormalizationLayer; reluLayer
        convolution1dLayer(5, 64, 'Padding', 'same'); batchNormalizationLayer; reluLayer
        maxPooling1dLayer(2, 'Stride', 2)
        convolution1dLayer(3, 128, 'Padding', 'same'); batchNormalizationLayer; reluLayer
        maxPooling1dLayer(2, 'Stride', 2)
        convolution1dLayer(3, 128, 'Padding', 'same'); batchNormalizationLayer; reluLayer
        globalAveragePooling1dLayer
        fullyConnectedLayer(128); reluLayer; dropoutLayer(0.4)
        fullyConnectedLayer(nc); softmaxLayer; classificationLayer];
    opts = trainingOptions('adam', 'MaxEpochs', MAX_EP, 'MiniBatchSize', 32, ...
        'InitialLearnRate', 1e-3, 'LearnRateSchedule', 'piecewise', ...
        'LearnRateDropPeriod', 30, 'LearnRateDropFactor', 0.5, 'L2Regularization', 1e-4, ...
        'Shuffle', 'every-epoch', 'ValidationData', {Xval, Yval}, 'ValidationFrequency', 30, ...
        'OutputNetwork', 'best-validation-loss', ...
        'ExecutionEnvironment', 'cpu', 'Verbose', false, 'Plots', 'none');
    net = trainNetwork(Xc, Ytr, layers, opts);
    sc  = predict(net, X_test);            % nTe x nClasses softmax (cols = master_order)
end


% =========================================================================
% SHARED ML PREPROCESSING (used by BOTH training and live)
% =========================================================================
function M = preprocess_sequence(Feat_Matrix, target_length)
    s = crop_gesture(Feat_Matrix);
    % selective mean-centering of positional channels (range, az, el) only
    s(:,1) = s(:,1) - mean(s(:,1));
    s(:,2) = s(:,2) - mean(s(:,2));
    s(:,3) = s(:,3) - mean(s(:,3));
    ot = linspace(1, size(s,1), size(s,1));
    nt = linspace(1, size(s,1), target_length);
    M = zeros(8, target_length);
    for ch = 1:8
        if ch >= 7   % linear for points/SNR (avoid spline overshoot)
            M(ch,:) = interp1(ot, s(:,ch), nt, 'linear');
        else
            M(ch,:) = interp1(ot, s(:,ch), nt, 'spline');
        end
    end
end

function out = time_warp(s)
    n = size(s,2); t = linspace(0,1,n);
    w = t + 0.08*sin(2*pi*t)*(rand-0.5)*2; w = (w-min(w))/(max(w)-min(w)); w = sort(w);
    out = zeros(size(s));
    for a = 1:size(s,1), out(a,:) = interp1(t, s(a,:), w, 'linear', 'extrap'); end
end

function cropped_sig = crop_gesture(full_sig)
    point_density = movmean(full_sig(:,8),15);
    threshold = 0.1*max(point_density);
    active = find(point_density > threshold);
    if isempty(active) || numel(active) < 10, cropped_sig = full_sig; return; end
    s = max(1, active(1)-15); e = min(size(full_sig,1), active(end)+15);
    cropped_sig = full_sig(s:e,:);
end


% =========================================================================
% DSP FRONT-END  (identical to the extraction script; used for LIVE inference)
% =========================================================================
function Feat_Matrix = process_correlator_mat(file_path)
    loaded = load(file_path); vars = fieldnames(loaded); d = loaded.(vars{1});
    no_of_lags_per_channel = 40; skip_lags = 2; time_step = 5E-3; fps = 1/time_step; lambda_cen = 3e8/6.75e9;
    lags = ones(1, 2 + (no_of_lags_per_channel*32)); N = floor((numel(d))/numel(lags))*numel(lags);
    chunks_a = reshape(d(1:N), numel(lags), []).'; chunks_a = chunks_a(:, skip_lags+1:end); num_frames = size(chunks_a,1);
    data = struct();
    for r=1:4, for t=1:4, for s=1:2
        idx=(t-1)*no_of_lags_per_channel*2 + (r-1)*no_of_lags_per_channel*8 + (s-1)*no_of_lags_per_channel + 1;
        data.(sprintf('t%dr%ds%d',t,r,s))=chunks_a(:, idx:idx+no_of_lags_per_channel-1);
    end, end, end
    clutter_complex = cell(4,4); alpha = 0.95;
    for t=1:4, for r=1:4
        raw_sig=data.(sprintf('t%dr%ds1',t,r))+1j*data.(sprintf('t%dr%ds2',t,r));
        c_est=zeros(1,size(raw_sig,2)); Y_out=zeros(size(raw_sig));
        for n=1:size(raw_sig,1), c_est=alpha*c_est+(1-alpha)*raw_sig(n,:); Y_out(n,:)=raw_sig(n,:)-c_est; end
        clutter_complex{t,r}=Y_out;
    end, end
    r_plot=(0:no_of_lags_per_channel-1)*0.15;
    p_tx_phys=lambda_cen*[0,0,0;0,0.5,0;0,1,0;0,1.5,0]';
    p_rx_phys=[(0:3)*lambda_cen/(2*1.13636); zeros(1,4); zeros(1,4)];
    pos_virtual=zeros(16,3); idx=1;
    for t_idx=1:4, for r_idx=1:4, pos_virtual(idx,:)=(p_tx_phys(:,t_idx)+p_rx_phys(:,r_idx))'; idx=idx+1; end, end
    X_all=zeros(16,no_of_lags_per_channel,num_frames); ch=1;
    for t_idx=1:4, for r_idx=1:4, X_all(ch,:,:)=permute(clutter_complex{t_idx,r_idx},[3,2,1]); ch=ch+1; end, end
    azimuth_angles=-60:2:60; elevation_angles=-60:2:60;
    [AZ_grid,EL_grid]=meshgrid(azimuth_angles,elevation_angles);
    phase_mat=(2*pi/lambda_cen)*(pos_virtual(:,1)*(cosd(EL_grid(:)').*sind(AZ_grid(:)')) + pos_virtual(:,2)*sind(EL_grid(:)'));
    A_mat=exp(1j*phase_mat);
    Master_Point_Cloud=[]; win_size=min(31,num_frames); half_win=floor(win_size/2);
    dop_win=min(32,num_frames); dop_half=floor(dop_win/2); N_fft_dop=max(64,2^nextpow2(num_frames));
    idx_range_global=find(r_plot>=1 & r_plot<=3.5);
    ham_cache=cell(num_frames+1,1);
    for f=1:num_frames
        [det_r_local,~]=run_1D_CFAR_sub(sum(abs(X_all(:,idx_range_global,f)).^2,1),4,4,3);
        if isempty(det_r_local), continue; end
        f_start=max(1,f-half_win); f_end=min(num_frames,f+half_win);
        for i=1:length(det_r_local)
            r_idx_global=idx_range_global(det_r_local(i));
            X_win=squeeze(X_all(:,r_idx_global,f_start:f_end)); if size(X_win,1)~=16, X_win=X_win(:).'; end
            Rxx_inv=inv((X_win*X_win')/size(X_win,2)+0.01*trace((X_win*X_win')/size(X_win,2))*eye(16));
            W_num=Rxx_inv*A_mat; W=W_num./sum(conj(A_mat).*W_num,1);
            cube_2d=reshape(abs(W'*X_all(:,r_idx_global,f)).^2,length(elevation_angles),length(azimuth_angles));
            [det_az,~]=run_1D_CFAR_sub(squeeze(max(cube_2d,[],1)),4,3,2);
            for j=1:length(det_az)
                [det_el,noise_el]=run_1D_CFAR_sub(cube_2d(:,det_az(j)),4,3,3);
                for k=1:length(det_el)
                    snr_val=10*log10(cube_2d(det_el(k),det_az(j))/noise_el(k));
                    if snr_val<2, continue; end
                    dop_start=max(1,f-dop_half); dop_end=min(num_frames,f+dop_half);
                    X_dop=squeeze(X_all(:,r_idx_global,dop_start:dop_end)); if size(X_dop,1)~=16, X_dop=X_dop(:).'; end
                    Lw=size(X_dop,2); if isempty(ham_cache{Lw}), ham_cache{Lw}=hamming(Lw)'; end
                    Doppler_Spectrum=fftshift(fft((W(:,sub2ind(size(cube_2d),det_el(k),det_az(j)))'*X_dop).*ham_cache{Lw},N_fft_dop));
                    [~,peak_dop_idx]=max(abs(Doppler_Spectrum));
                    if abs((peak_dop_idx-(N_fft_dop/2+1))*(lambda_cen/(2*N_fft_dop*time_step)))>0.8, continue; end
                    Master_Point_Cloud=[Master_Point_Cloud; r_idx_global,det_az(j),det_el(k),snr_val,peak_dop_idx,f]; %#ok<AGROW>
                end
            end
        end
    end
    [Feat_Matrix,~]=extract_temporal_features(Master_Point_Cloud,num_frames,r_plot,azimuth_angles,elevation_angles,lambda_cen,fps,N_fft_dop);
end

function [det_idx,noise]=run_1D_CFAR_sub(signal,num_train,num_guard,thresh)
    signal=signal(:); N=length(signal); det_idx=[]; noise=[];
    for i=1:N
        left=[]; right=[];
        if (i-num_guard-1)>=1, left=signal(max(1,i-num_guard-num_train):i-num_guard-1); end
        if (i+num_guard+1)<=N, right=signal(i+num_guard+1:min(N,i+num_guard+num_train)); end
        nc=[left;right]; if isempty(nc), nl=mean(signal); else, nl=mean(nc); end
        if signal(i)>nl*thresh, det_idx(end+1,1)=i; noise(end+1,1)=nl; end %#ok<AGROW>
    end
end

function [feat_mat,num_frames]=extract_temporal_features(Cloud,num_frames,r_axis,az_axis,el_axis,lambda_cen,fps,N_fft)
    feat_mat=NaN(num_frames,8); if isempty(Cloud), feat_mat(:)=0; return; end
    zero_dop=(N_fft/2)+1; v_res=lambda_cen/(2*N_fft*(1/fps));
    for f=1:num_frames
        idx=find(Cloud(:,6)==f);
        if isempty(idx), feat_mat(f,8)=0; continue; end
        r_phys=r_axis(Cloud(idx,1))'; az_phys=az_axis(Cloud(idx,2))'; el_phys=el_axis(Cloud(idx,3))';
        snr_db=Cloud(idx,4); dop_vel=(Cloud(idx,5)-zero_dop)*v_res; lin_pwr=10.^(snr_db/10);
        valid_power_idx=find(lin_pwr>=0.1*max(lin_pwr));
        valid_el=abs(el_phys(valid_power_idx))<=25;
        valid_az=abs(az_phys(valid_power_idx))<=60;
        valid_vel=abs(dop_vel(valid_power_idx))>=0.05 & abs(dop_vel(valid_power_idx))<=0.8;
        top_idx=valid_power_idx(valid_el & valid_az & valid_vel);
        if isempty(top_idx), [~,top_idx]=max(lin_pwr); end
        tot_pwr=sum(lin_pwr(top_idx));
        feat_mat(f,1)=(sum(r_phys(top_idx).*lin_pwr(top_idx))/tot_pwr)/5.0;
        feat_mat(f,2)=(sum(az_phys(top_idx).*lin_pwr(top_idx))/tot_pwr)/60.0;
        feat_mat(f,3)=(sum(el_phys(top_idx).*lin_pwr(top_idx))/tot_pwr)/60.0;
        feat_mat(f,4)=mean(dop_vel)/2.0;
        feat_mat(f,7)=mean(snr_db)/20.0;
        feat_mat(f,8)=length(top_idx)/50.0;
    end
    feat_mat=fillmissing(feat_mat,'previous'); feat_mat=fillmissing(feat_mat,'next'); feat_mat(isnan(feat_mat))=0;
    feat_mat=movmean(movmedian(feat_mat,5,1),15,1);
    feat_mat(2:end,5)=diff(feat_mat(:,2))*10; feat_mat(2:end,6)=diff(feat_mat(:,3))*10; feat_mat(1,5:6)=feat_mat(2,5:6);
end
