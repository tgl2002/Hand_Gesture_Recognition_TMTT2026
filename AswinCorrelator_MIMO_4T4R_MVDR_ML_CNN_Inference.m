% =========================================================================
% 1D-CNN ENSEMBLE -- INFERENCE / EVALUATION ONLY
% -------------------------------------------------------------------------
% Loads a previously trained ensemble (CNN_Gesture_Model.mat) and evaluates
% it on the m4/m5 test files, plotting the confusion matrix over all gesture
% types. No training -> runs in seconds.
% Train first with AswinCorrelator_MIMO_4T4R_MVDR_ML_CNN_Train.m.
%
% Uses the SAME preprocessing as training, so the result matches the offline
% evaluation produced by the training script.
% =========================================================================
clc; clear; close all;

%MODEL_FILE = 'CNN_Gesture_Model.mat';
MODEL_FILE = 'CNN_Gesture_Model_7types_final.mat';
DATASET    = 'Gesture_Dataset_495samples_final.mat';
TEST_MEAS  = ["m4","m5"];     % which measurement repetitions to evaluate on

% --- 1. LOAD TRAINED MODEL ---
if ~isfile(MODEL_FILE)
    error('Model file "%s" not found. Run the CNN_Train script first.', MODEL_FILE);
end
fprintf("Loading model %s ...\n", MODEL_FILE);
S = load(MODEL_FILE);
nets = S.nets; master_order = S.master_order;
if isfield(S,'target_length'), target_length = S.target_length; else, target_length = 50; end
fprintf("   -> %d-net ensemble, %d classes.\n", numel(nets), numel(master_order));

% --- 2. LOAD DATASET & SELECT TEST FILES ---
fprintf("Loading %s ...\n", DATASET);
load(DATASET, 'X_data', 'Y_labels', 'Meas_IDs');
Meas_IDs = string(Meas_IDs);
% Keep ONLY the gestures the model was trained on (robust to reduced classes):
keep = ismember(string(Y_labels), string(master_order));
X_data = X_data(keep); Y_labels = Y_labels(keep); Meas_IDs = Meas_IDs(keep);
Y_labels = categorical(string(Y_labels), master_order);
is_test  = ismember(Meas_IDs, TEST_MEAS);
X_test   = X_data(is_test);
Y_test   = reordercats(Y_labels(is_test), master_order);
nTe = numel(X_test); cats = categories(Y_test);
fprintf("   -> %d test samples (%s).\n", nTe, strjoin(cellstr(TEST_MEAS), ','));

% --- 3. PREPROCESS (identical to training) ---
X_seq = cell(nTe,1);
for i = 1:nTe, X_seq{i} = preprocess_sequence(X_test{i}, target_length); end

% --- 4. ENSEMBLE INFERENCE (average softmax over members) ---
scores = zeros(nTe, numel(cats), numel(nets));
for k = 1:numel(nets)
    scores(:,:,k) = predict(nets{k}, X_seq);
end
avg = mean(scores, 3);
[~, pidx] = max(avg, [], 2);
Y_pred = categorical(cats(pidx), cats);
% guardrail: almost-empty point cloud => 'empty' (only if 'empty' is a class)
emptyCol = find(strcmp(cats,'empty'));
if ~isempty(emptyCol)
    for i = 1:nTe
        if mean(X_seq{i}(8,:)) < 0.02, Y_pred(i) = cats{emptyCol}; end
    end
end
Y_pred = reordercats(Y_pred, master_order);

% --- 5. RESULTS ---
accuracy = sum(Y_pred == Y_test)/nTe*100;
fprintf("\n==== CNN ENSEMBLE -- TEST EVALUATION ====\n");
fprintf("Overall accuracy: %.2f%%  (n=%d)\n", accuracy, nTe);
fprintf("\nPer-gesture recall:\n");
for c = 1:numel(cats)
    m = Y_test==cats{c};
    if any(m), fprintf("  %-6s %.1f%%\n", cats{c}, 100*sum(Y_pred(m)==Y_test(m))/sum(m)); end
end

figure('Name','CNN Ensemble -- Confusion Matrix (m4/m5)','Position',[200 200 850 650]);
cm = confusionchart(Y_test, Y_pred);
cm.Title = sprintf('1D-CNN Ensemble (K=%d)  (Accuracy: %.1f%%)', numel(nets), accuracy);
cm.RowSummary = 'row-normalized';
cm.ColumnSummary = 'column-normalized';
cm.FontSize = 25;


% =========================================================================
% SHARED ML PREPROCESSING (identical to the training script)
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

function cropped_sig = crop_gesture(full_sig)
    point_density = movmean(full_sig(:,8),15);
    threshold = 0.1*max(point_density);
    active = find(point_density > threshold);
    if isempty(active) || numel(active) < 10, cropped_sig = full_sig; return; end
    s = max(1, active(1)-15); e = min(size(full_sig,1), active(end)+15);
    cropped_sig = full_sig(s:e,:);
end
