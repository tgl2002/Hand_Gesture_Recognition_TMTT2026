This folder contain a data extraction script which can extract the hand gesture data sets from Zenodo folder (https://zenodo.org/records/21828912?token=eyJhbGciOiJIUzUxMiJ9.eyJpZCI6IjY4YjkzOTk2LWEyNjctNGJhNi04NjkzLTczMTJlZjk3OWY1OSIsImRhdGEiOnt9LCJyYW5kb20iOiIxZGU3NTY0ZDM5MGU1NjM4MjhiMzczNzk1MzllNjdmZCJ9.kBAx22oLNFK5ZoWuwAu-J-WJHPGd4JmANfZ8uu6hi9nvGA3qGhg_gTT43cY-na4TMSOg9ZTCvVvxISwQBBsFHg). The datasets has 3 human, 10 types of hand gestures, each person repeate a 5 same hand type by 3 time which result in the file name of (e.g, Tl, Tl2, TL3, Ab, Ab2, Ab3, Yi, Yi2, Yi3). In total there are 150 samples for each person (not indlucing empty hand measurment) results in a total of 450 dtaset.

The extraction file (AswinCorrelator_MIMO_4T4R_MVDR_ML_Extraction.m)can be use to set whatever combination the dataset (e.g. gesture type, amount of sample per gesture, which subject human)the user want to extract.

The extracted model file can be used for both CNN and Random forest script.

For CNN code. there are three files AswinCorrelator_MIMO_4T4R_MVDR_ML_CNN.m is a combination of Training+Inference, and AswinCorrelator_MIMO_4T4R_MVDR_CNN_Train.m is training script that the training information can be saved, AswinCorrelator_MIMO_4T4R_MVDR_CNN_Inference.m load the saved file tp perform inferene
For CNN, an example CNN model file trainiec by 11 types incluing emtpy(CNN_Gesture_Model_11types_final.mat) and 7 types inclufinh empty (CNN_Gesture_Model_7types_final.mat) are provided, which use the training of all 15 samples per gesture type perperson


For Randon Forest script, since the traning time is negligible short, only one combination (train and inference) script is provide.
