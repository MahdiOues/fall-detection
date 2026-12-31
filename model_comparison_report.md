# GRU vs TCN comparison

## Conclusion

The two models perform very similarly. No difference in F1 was detected. The GRU has a slightly higher ROC-AUC, misses fewer falls and runs faster, so we suggest it as the primary classifier. Validation results favour it too, so this choice does not depend on the test split.

## Setup

Both models use the same data: Majid's `sequences_X.npy` (30 frames x 66 features), the same train, validation and test split, and the same `feature_mean.npy` and `feature_std.npy`. Video probability is the maximum window probability. Each threshold was chosen by validation window F1.

| | GRU | TCN |
|---|---|---|
| Architecture | 2 layers, hidden size 96 | 4 causal residual blocks, 64 channels, kernel 3, dilations 1, 2, 4, 8 |
| Parameters | 122,113 | 112,577 |
| Best epoch | 6 | 7 |
| Best validation loss | 0.2376 | 0.2519 |
| Threshold | 0.40 | 0.50 |

The TCN was trained with the GRU's loss, optimizer, sampler, scheduler, early stopping, batch size and seed. It zeroes padded frames inside the model. The GRU does not, and zeroing them for the GRU left its validation metrics unchanged.

## Validation

| Model | Level | Precision | Recall | F1 | Accuracy | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| GRU | Window | 0.891 | 0.899 | 0.895 | 0.917 | 0.968 | 0.960 |
| TCN | Window | 0.882 | 0.894 | 0.888 | 0.911 | 0.966 | 0.954 |
| GRU | Video | 0.792 | 0.989 | 0.879 | 0.888 | 0.988 | 0.984 |
| TCN | Video | 0.787 | 0.989 | 0.876 | 0.885 | 0.986 | 0.980 |

## Test

| Model | Level | Precision | Recall | F1 | Accuracy | ROC-AUC | PR-AUC | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GRU | Window | 0.895 | 0.909 | 0.902 | 0.912 | 0.970 | 0.968 | 4394 | 410 | 351 | 3489 |
| TCN | Window | 0.900 | 0.897 | 0.899 | 0.910 | 0.964 | 0.958 | 4423 | 381 | 397 | 3443 |
| GRU | Video | 0.815 | 0.998 | 0.897 | 0.894 | 0.993 | 0.992 | 408 | 100 | 1 | 441 |
| TCN | Video | 0.827 | 0.993 | 0.902 | 0.900 | 0.988 | 0.986 | 416 | 92 | 3 | 439 |

## Is the gap larger than sampling noise?

Paired bootstrap, 2000 resamples of the test set, TCN minus GRU, 95% intervals. The test set has 950 videos in 81 groups; the largest group has 151 videos.

| Level | Resampled by | F1 | ROC-AUC |
|---|---|---|---|
| Window | Video | -0.0143 to +0.0086 | -0.0120 to -0.0004 |
| Window | Group | -0.0140 to +0.0077 | -0.0127 to -0.0007 |
| Video | Video | -0.0085 to +0.0191 | -0.0097 to -0.0009 |
| Video | Group | -0.0090 to +0.0201 | -0.0099 to -0.0011 |

The F1 intervals include zero. The ROC-AUC intervals are just below zero, a small advantage for the GRU.

## Errors on test videos

| Outcome | Videos |
|---|---:|
| Both right | 824 |
| Only GRU right | 25 |
| Only TCN right | 31 |
| Both wrong | 70 |

Falls missed: the GRU missed `fall__c_d_0095`. The TCN missed `fall__c_d_0095`, `fall__c_d_0144` and `fall__s_m_02`.

## Inference time

Classifier only, on the Kaggle GPU, median per batch. Pose estimation and tracking are not included.

| Model | 1 window | 512 windows |
|---|---:|---:|
| GRU | 0.77 ms | 2.80 ms |
| TCN | 2.13 ms | 3.30 ms |

## Limits

- Each model was trained once. The bootstrap covers which videos are in the test set, not variation between training runs.
- At video level, both models raise many false alarms: 100 (GRU) and 92 (TCN) of 508 videos without a fall.
- Training used the most confident person in each frame, not tracked identities. Live use with ByteTrack still needs to be tested.
- Neither model has been tested on student-recorded videos.
