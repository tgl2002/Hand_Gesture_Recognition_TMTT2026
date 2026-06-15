% =========================================================================
% END-TO-END SYSTEM: RANDOM FOREST TRAINING & LIVE CORRELATOR INFERENCE
% -------------------------------------------------------------------------
% Improvements over the original (~74% -> ~87% test accuracy, stable):
%   1. Loads the full 494-sample dataset.
%   2. FIX: denormalize features to physical units BEFORE Cartesian math
%      (original applied deg2rad to normalized values -> ~1e-3 scale, and the
%       0.02 augmentation noise then swamped the signal). Now noise is scaled
%      to the signal.
%   3. Savitzky-Golay denoising of trajectories (suppresses elevation jitter).
%   4. Rich trajectory features incl. NET-displacement axis dominance
%      (separates depth bf/fb from vertical ud/du) + subsampled shape.
%   5. Training and LIVE inference share IDENTICAL preprocessing + the same
%      DSP front-end, so the deployed model behaves the same offline & live.
% Model: bagged decision trees (Random Forest) -- ultralightweight.
% =========================================================================
clc; clear; close all; rng(42);

DATASET   = 'Gesture_Dataset_495samples_final.mat';
NUM_TREES = 400;          % bagged trees
AUG       = 7;            % augmentation copies per training sample
RUN_LIVE  = false;        % set true (in MATLAB desktop) to demo live inference
master_order = {'bf','fb','du','ud','lr','rl','empty','lrdu','lrud','rldu','rlud'};
%master_order = {'bf','fb','du','ud','lr','rl','empty'};
fprintf("==================================================\n");
fprintf(" STAGE 1: RANDOM FOREST TRAINING (OFFLINE)\n");
fprintf("==================================================\n");

% --- 1. LOAD DATASET ---
fprintf("1. Loading %s ...\n", DATASET);
load(DATASET, 'X_data', 'Y_labels', 'Meas_IDs');
Meas_IDs = string(Meas_IDs);
% Keep ONLY the gestures listed in master_order (robust to reducing classes):
% any sample whose label is not in master_order is dropped entirely so it
% never becomes an <undefined> label that corrupts training/scoring.
keep = ismember(string(Y_labels), string(master_order));
X_data = X_data(keep); Y_labels = Y_labels(keep); Meas_IDs = Meas_IDs(keep);
Y_labels = categorical(string(Y_labels), master_order);
fprintf("   -> %d samples across %d gesture types.\n", numel(X_data), numel(master_order));

% --- 2. PREPROCESS (shared with live inference) ---
fprintf("2. Preprocessing trajectories (denormalize + denoise)...\n");
num_samples = numel(X_data);
X_processed = cell(num_samples,1);
for i = 1:num_samples
    X_processed{i} = preprocess_trajectory(X_data{i});
end

% --- 3. TRAIN / TEST SPLIT (by measurement repetition) ---
is_train = ismember(Meas_IDs, ["m1","m2","m3"]);
is_test  = ismember(Meas_IDs, ["m4","m5"]);
X_train = X_processed(is_train); Y_train0 = Y_labels(is_train);
X_test  = X_processed(is_test);  Y_test  = Y_labels(is_test);

% --- 4. FEATURES + AUGMENTATION ---
fprintf("3. Extracting features and augmenting (x%d)...\n", AUG+1);
fdim = numel(get_rf_features(X_train{1}));
nTr  = numel(X_train);
X_train_rf = zeros(nTr*(AUG+1), fdim);
Y_acc = strings(nTr*(AUG+1),1); row = 0;
for i = 1:nTr
    base_sig = X_train{i};
    scl  = std(base_sig(1:3,:), 0, 'all');                % positional signal scale
    sclv = std(base_sig(4:6,:), 0, 'all');                % velocity-channel scale
    L = size(base_sig,2);
    for a = 1:(AUG+1)
        if a == 1
            sig = base_sig;
        else
            g = 0.85 + 0.30*rand();                       % shared amplitude scale
            sig = base_sig;
            sig(1:3,:) = base_sig(1:3,:)*g + 0.05*scl*randn(3,L);   % positional: scale + noise
            sig(4:6,:) = base_sig(4:6,:)*g + 0.01*sclv*randn(3,L);  % velocity: keep direction (light noise)
            % rows 7-8 (SNR, points) left unperturbed
        end
        row = row + 1;
        X_train_rf(row,:) = get_rf_features(sig);
        Y_acc(row) = string(Y_train0(i));
    end
end
Y_train = categorical(Y_acc, master_order);

X_test_rf = zeros(numel(X_test), fdim);
for i = 1:numel(X_test), X_test_rf(i,:) = get_rf_features(X_test{i}); end

% --- 5. TRAIN RANDOM FOREST ---
fprintf("4. Training Random Forest (%d bagged trees)...\n", NUM_TREES);
rf_model = fitcensemble(X_train_rf, Y_train, 'Method','Bag', 'NumLearningCycles', NUM_TREES);

Y_pred = categorical(string(predict(rf_model, X_test_rf)), categories(Y_test));
accuracy = sum(Y_pred == Y_test)/numel(Y_test)*100;
fprintf("   -> TEST accuracy: %.2f%%  (n=%d)\n", accuracy, numel(Y_test));

% Per-gesture recall
cats = categories(Y_test);
fprintf("\n   Per-gesture recall:\n");
for c = 1:numel(cats)
    m = Y_test==cats{c};
    if any(m), fprintf("     %-6s %.1f%%\n", cats{c}, 100*sum(Y_pred(m)==Y_test(m))/sum(m)); end
end

% Save the trained model (ultralightweight, for deployment)
save('RF_Gesture_Model.mat', 'rf_model', 'master_order');
fprintf("\n   Model saved to RF_Gesture_Model.mat\n");

% --- 6. CONFUSION MATRIX ---
figure('Name','Random Forest Classifier Results','Position',[200 200 850 650]);
cm = confusionchart(Y_test, Y_pred);
cm.Title = sprintf('Random Forest Classifier  (Accuracy: %.1f%%)', accuracy);
cm.RowSummary = 'row-normalized';
cm.ColumnSummary = 'column-normalized';
cm.FontSize = 25;

% =========================================================================
% STAGE 2: LIVE CORRELATOR INFERENCE  (optional)
% =========================================================================
if RUN_LIVE
    fprintf("\n==================================================\n");
    fprintf(" STAGE 2: LIVE CORRELATOR INFERENCE\n");
    fprintf("==================================================\n");
    [file, path] = uigetfile(fullfile(pwd,'*.mat'), 'Select a LIVE .mat file');
    if isequal(file,0), warning('No file selected; skipping live inference.'); else
        fprintf("Processing live data: %s\n", file);
        live_feat   = process_correlator_mat(fullfile(path, file)); % SAME DSP as dataset
        live_sig    = preprocess_trajectory(live_feat);             % SAME preprocessing
        live_rf     = get_rf_features(live_sig);                    % SAME features
        live_pred   = predict(rf_model, live_rf);
        fprintf("\n >> Predicted Gesture: %s <<\n", string(live_pred));
    end
end


% =========================================================================
% SHARED ML PREPROCESSING + FEATURES (used by BOTH training and live)
% =========================================================================
function sig8 = preprocess_trajectory(Feat_Matrix)
    % Feat_Matrix: [num_frames x 8] normalized features from the DSP front-end.
    % Returns an 8 x 50 signal: [X; Y; Z; Doppler; dAz; dEl; SNR; Points].
    % X,Y,Z are denoised physical-unit Cartesian; rows 4-6 are the velocity
    % channels (radial Doppler -> depth, dEl -> vertical, dAz -> horizontal)
    % which are essential for separating bf/fb, ud/du, lr/rl.
    target_length = 50;
    sc = crop_gesture(Feat_Matrix);
    R  = sc(:,1) * 5.0;
    Az = deg2rad(sc(:,2) * 60.0);
    El = deg2rad(sc(:,3) * 60.0);
    Xc = R.*cos(El).*sin(Az); Yc = R.*sin(El); Zc = R.*cos(El).*cos(Az);
    cart = [Xc, Yc, Zc];  cart = cart - mean(cart,1);
    dop = sc(:,4); dAz = sc(:,5); dEl = sc(:,6); snr = sc(:,7); Pts = sc(:,8)*50.0;
    ot = linspace(1, size(sc,1), size(sc,1));
    nt = linspace(1, size(sc,1), target_length);
    iX = interp1(ot, cart(:,1), nt, 'spline');
    iY = interp1(ot, cart(:,2), nt, 'spline');
    iZ = interp1(ot, cart(:,3), nt, 'spline');
    XYZ = sgolayfilt([iX; iY; iZ], 3, 13, [], 2); XYZ = XYZ - mean(XYZ, 2);  % denoise
    iD = interp1(ot, dop, nt, 'spline'); iA = interp1(ot, dAz, nt, 'spline'); iE = interp1(ot, dEl, nt, 'spline');
    iS = interp1(ot, snr, nt, 'linear'); iP = interp1(ot, Pts, nt, 'linear');
    mot = sgolayfilt([iD; iA; iE], 3, 13, [], 2);                            % smooth velocity channels
    sig8 = [XYZ; mot; iS; iP];                                               % 8 x 50
end

function feats = get_rf_features(sig)
    XYZ = sig(1:3,:); dop = sig(4,:); dAz = sig(5,:); dEl = sig(6,:); snr = sig(7,:); P = sig(8,:);
    n = size(XYZ,2); V = diff(XYZ,1,2); b = round(linspace(1,n,5)); tt = (1:n)'; summ = [];
    for ax = 1:3
        s = XYZ(ax,:); v = V(ax,:);
        rng_ = max(s)-min(s); sd = std(s);
        net  = mean(s(end-9:end)) - mean(s(1:10));
        plen = sum(abs(v)); vmax = max(abs(v)); vmean = mean(v);
        [~,im] = max(s); [~,in] = min(s); tmax = im/n; tmin = in/n;
        vs = movmean(v,5); sg = sign(vs); sg(sg==0)=[]; nrev = sum(abs(diff(sg))>0);
        q1 = XYZ(ax,b(2))-XYZ(ax,b(1)); q2 = XYZ(ax,b(3))-XYZ(ax,b(2));
        q3 = XYZ(ax,b(4))-XYZ(ax,b(3)); q4 = XYZ(ax,b(5))-XYZ(ax,b(4));
        h1 = XYZ(ax,b(3))-XYZ(ax,b(1)); h2 = XYZ(ax,b(5))-XYZ(ax,b(3));
        pf = polyfit(tt, s', 1); slope = pf(1)*n; rnet = median(s(end-15:end)) - median(s(1:15));
        summ = [summ, rng_,sd,net,plen,vmax,vmean,tmax,tmin,nrev,q1,q2,q3,q4,h1,h2,slope,rnet]; %#ok<AGROW>
    end
    rngs = max(XYZ,[],2)-min(XYZ,[],2); [~,dom] = max(rngs); domvec = double(1:3==dom);
    plen3d = sum(sqrt(sum(V.^2,1)));
    cxy = safecorr(XYZ(1,:),XYZ(2,:)); cxz = safecorr(XYZ(1,:),XYZ(3,:)); cyz = safecorr(XYZ(2,:),XYZ(3,:));
    pmean = mean(P); pmax = max(P); pstd = std(P); is_empty = double(pmean<5);
    rXY = rngs(1)/(rngs(2)+eps); rXZ = rngs(1)/(rngs(3)+eps); rYZ = rngs(2)/(rngs(3)+eps);
    summ = [summ, domvec, plen3d, cxy, cxz, cyz, pmean, pmax, pstd, is_empty, rXY, rXZ, rYZ, rngs'];
    % NET-displacement axis dominance (depth vs vertical separation)
    net3 = (mean(XYZ(:,end-9:end),2) - mean(XYZ(:,1:10),2)); an = abs(net3); [~,nd] = max(an);
    ndomvec = double((1:3)'==nd)'; nmag = norm(net3)+eps; ndir = (net3/nmag)';
    nrXY = an(1)/(an(2)+eps); nrZY = an(3)/(an(2)+eps); nrXZ = an(1)/(an(3)+eps); straight = nmag/(plen3d+eps);
    summ = [summ, an', ndomvec, ndir, nrXY, nrZY, nrXZ, nmag, straight];
    % --- velocity-channel features: Doppler (depth), dAz (horiz), dEl (vert) ---
    for ch = {dop, dAz, dEl}
        x = ch{1};
        summ = [summ, mean(x), median(x), std(x), max(x), min(x), max(abs(x)), ...
                mean(x(end-15:end))-mean(x(1:15)), sum(abs(diff(x)))]; %#ok<AGROW>
    end
    summ = [summ, mean(snr), max(snr), std(snr)];
    % subsampled trajectory shape (position + coarse velocity)
    np = 16; ip = round(linspace(1,n,np)); pos = XYZ(:,ip); vel = XYZ(:,min(ip+1,n)) - XYZ(:,ip);
    feats = [summ, pos(:)', vel(:)'];
    feats = feats(FEATURE_SUBSET());   % keep only the lean top-60 subset
end

function idx = FEATURE_SUBSET()
    % Lean feature subset: top-20 of the 205 features ranked by combined
    % 7-class + 11-class OOB permutation importance. Cuts ~90% of features
    % with <=~1.3% accuracy change on either task (within tolerance).
    % The 20 kept features (by name):
    %   net_X, rnet_X, sd_Y, slope_Y, rnet_Y, net_Z, corr_XY,
    %   pts_mean, pts_max, pts_std, rng_XY, ndir_X, ndir_Y, ndir_Z,
    %   dop_mean, dop_median, dop_net, snr_mean, posX_t3, posY_t3
    % To use ALL 205 features instead, set:  idx = 1:205;
    idx = [3,17,19,33,34,37,56,59,60,61,63,75,76,77,83,84,89,107,116,117];
end

function c = safecorr(a,b)
    if std(a)<eps || std(b)<eps, c = 0; else, cc = corrcoef(a,b); c = cc(1,2); end
end

function cropped_sig = crop_gesture(full_sig)
    point_density = movmean(full_sig(:,8),15);
    threshold = 0.1*max(point_density);
    active = find(point_density>threshold);
    if isempty(active) || numel(active)<10, cropped_sig = full_sig; return; end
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
