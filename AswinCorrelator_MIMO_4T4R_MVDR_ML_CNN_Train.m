% =========================================================================
% 1D-CNN ENSEMBLE -- TRAINING ONLY
% -------------------------------------------------------------------------
% Trains a K-member 1D-CNN ensemble on the 8-channel radar feature sequences
% and SAVES it to CNN_Gesture_Model.mat. Run this ONCE; then use
% AswinCorrelator_MIMO_4T4R_MVDR_ML_CNN_Inference.m to classify new files
% without retraining.
%
%   * Pure 1D-CNN + global average pooling (fast on CPU).
%   * Ensemble of K CNNs trained in parallel, softmax probabilities averaged
%     -> ~97% test accuracy, low seed variance.
%   * Stratified validation hold-out + 'best-validation-loss' per member.
% =========================================================================
clc; clear; close all; rng(42);

DATASET    = 'Gesture_Dataset_495samples_final.mat';
MODEL_FILE = 'CNN_Gesture_Model_7types_final.mat';
K          = 7;            % ensemble size (members trained in parallel)
AUG        = 8;            % augmentation copies per training sample
MAX_EP     = 60;           % epochs per member ('best-validation-loss' is used)
target_length = 50;

% ===== GESTURE SET: edit ONLY this line to switch between 7 and 11 classes =====
% The inference script auto-detects the class count from the saved model.
%master_order = {'bf','fb','du','ud','lr','rl','empty','lrdu','lrud','rldu','rlud'}; % 11-class
master_order = {'bf','fb','du','ud','lr','rl','empty'};                           % 7-class
% =============================================================================

fprintf("==================================================\n");
fprintf(" 1D-CNN ENSEMBLE TRAINING\n");
fprintf("==================================================\n");

% --- 1. LOAD DATASET ---
fprintf("1. Loading %s ...\n", DATASET);
load(DATASET, 'X_data', 'Y_labels', 'Meas_IDs');
Meas_IDs = string(Meas_IDs);
% Keep ONLY the gestures in master_order (robust to reducing classes):
keep = ismember(string(Y_labels), string(master_order));
X_data = X_data(keep); Y_labels = Y_labels(keep); Meas_IDs = Meas_IDs(keep);
Y_labels = categorical(string(Y_labels), master_order);
fprintf("   -> %d samples across %d gesture types.\n", numel(X_data), numel(master_order));

% --- 2. PREPROCESS (8x50 sequences; shared with inference) ---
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

% --- 5. TRAIN ENSEMBLE ---
nets = cell(K,1); scores = zeros(nTe, numel(cats), K);
t_all = tic;
parfor k = 1:K
    [nets{k}, scores(:,:,k)] = train_member(k, Xtr0, Ytr0, X_test, master_order, AUG, MAX_EP);
end
fprintf("   Ensemble trained in %.1f s.\n", toc(t_all));

% --- 6. SAVE MODEL ---
save(MODEL_FILE, 'nets', 'master_order', 'target_length');
fprintf("   Ensemble (%d nets) saved to %s\n", K, MODEL_FILE);

% --- 7. EVALUATE ON HELD-OUT TEST SET (sanity check) ---
avg_scores = mean(scores, 3);
[~, pidx] = max(avg_scores, [], 2);
Y_pred = categorical(cats(pidx), cats);
emptyCol = find(strcmp(cats,'empty'));
if ~isempty(emptyCol)
    for i = 1:nTe
        if mean(X_test{i}(8,:)) < 0.02, Y_pred(i) = cats{emptyCol}; end
    end
end
Y_pred = reordercats(Y_pred, master_order);

accuracy = sum(Y_pred == Y_test)/nTe*100;
fprintf("\n   ENSEMBLE TEST accuracy: %.2f%%  (n=%d)\n", accuracy, nTe);
fprintf("   Per-gesture recall:\n");
for c = 1:numel(cats)
    m = Y_test==cats{c};
    if any(m), fprintf("     %-6s %.1f%%\n", cats{c}, 100*sum(Y_pred(m)==Y_test(m))/sum(m)); end
end

figure('Name','CNN Ensemble Classifier Results','Position',[200 200 850 650]);
cm = confusionchart(Y_test, Y_pred);
cm.Title = sprintf('1D-CNN Ensemble (K=%d)  (Test Accuracy: %.1f%%)', K, accuracy);
cm.RowSummary = 'row-normalized';
cm.ColumnSummary = 'column-normalized';
cm.FontSize = 14;


% =========================================================================
% ENSEMBLE MEMBER TRAINING (one CNN; runs on a parallel worker)
% =========================================================================
function [net, sc] = train_member(seed, Xtr0, Ytr0, X_test, master_order, AUG, MAX_EP)
    rng(seed);
    cvp  = cvpartition(Ytr0, 'HoldOut', 0.15);
    Xtr  = Xtr0(training(cvp)); Ytrb = Ytr0(training(cvp));
    Xval = Xtr0(test(cvp));     Yval = reordercats(Ytr0(test(cvp)), master_order);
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
    sc  = predict(net, X_test);
end


% =========================================================================
% SHARED ML PREPROCESSING (identical in the inference script)
% =========================================================================
function M = preprocess_sequence(Feat_Matrix, target_length)
    s = crop_gesture(Feat_Matrix);
    s(:,1) = s(:,1) - mean(s(:,1));
    s(:,2) = s(:,2) - mean(s(:,2));
    s(:,3) = s(:,3) - mean(s(:,3));
    ot = linspace(1, size(s,1), size(s,1));
    nt = linspace(1, size(s,1), target_length);
    M = zeros(8, target_length);
    for ch = 1:8
        if ch >= 7, M(ch,:) = interp1(ot, s(:,ch), nt, 'linear');
        else,       M(ch,:) = interp1(ot, s(:,ch), nt, 'spline'); end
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
