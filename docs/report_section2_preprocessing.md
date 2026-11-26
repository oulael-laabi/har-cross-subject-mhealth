# §2 Preprocessing pipeline — draft (Oula)

*Numbers come from `python -m experiments.eda` and
`python -m experiments.exp_preprocessing_leakage` (seed 42). Figures in `results/`.*

## 2.1 The raw data

MHEALTH contains one continuous recording per subject (10 healthy volunteers),
sampled at 50 Hz, with 23 channels from three body-worn units: chest
(3-axis accelerometer + 2 ECG leads), left ankle and right lower arm
(accelerometer, gyroscope and magnetometer each). Each row carries one of
12 activity labels or 0. The dataset has 1,215,745 rows, but **71.8 % are label 0**:
unlabeled transitions between the scripted activities.

Each activity lasts about one minute per subject (61.4 s for 8 of the 12),
except jumping front and back (≈ 20.7 s, 3 × fewer samples, Fig. `fig_eda_durations`).
Each activity is a single contiguous block per subject, with one exception:
climbing stairs is split into up to 6 blocks for some subjects.

## 2.2 Choices and their justification

| Step | Choice | Justification |
|---|---|---|
| Null class | Remove label 0 (343,195 rows kept) | It is not an activity but a mix of transitions; keeping it would make it the majority class (72 %) and dominate the metric. |
| Segmentation | Sliding windows of 128 samples (2.56 s) | Walking has a stride period of ≈ 1.1 s at the ankle (Fig. `fig_eda_signals`), so a window covers about two cycles; it is also the standard length in HAR. |
| Window boundaries | Windows built **inside** each contiguous activity block | Every window has a single, unambiguous label; no window mixes two activities. |
| Overlap | 50 % (step 64) | Doubles the number of examples (2,670 → 5,223) without changing the LOSO score (A1). |
| Features | 7 statistics per channel (mean, std, min, max, median, IQR, RMS) → 161 features | Cheap, interpretable and suited to classical models; they capture posture (mean = gravity direction) and movement intensity (std, RMS, range). |
| Normalization | `StandardScaler` inside the scikit-learn `Pipeline` | Fitted on training folds only, so no statistic from test subjects reaches training. |
| Evaluation reference | LOSO (Leave-One-Subject-Out) | Matches the real use case: a device worn by a person never seen in training. |

## 2.3 Does preprocessing leak information? (Experiment A)

Fixed hyperparameters, so that only the preprocessing changes. Macro-F1:

**A1 — window overlap** (`fig_overlap`)

| Overlap | Windows | kNN random | kNN LOSO | RF random | RF LOSO |
|---|---|---|---|---|---|
| 0 % | 2,670 | 0.992 | 0.902 | 1.000 | 0.955 |
| 50 % | 5,223 | 0.999 | 0.905 | 0.999 | 0.954 |
| 75 % | 10,334 | 0.999 | 0.908 | 1.000 | 0.954 |

Overlap barely changes the estimate (≤ 0.007). The random split is already
near 1.0 **without any overlap**: windows from the same one-minute block of the
same person fall on both sides of the split, so the model recognizes the
person's recording rather than generalizing.

**A2 — normalization fitted on all data vs per fold**

| Model | LOSO, per fold | LOSO, global (leaky) |
|---|---|---|
| kNN | 0.9046 | 0.9056 |
| Random Forest | 0.9537 | 0.9537 |

The leak is negligible here: trees split on thresholds, which are invariant to
a monotonic rescaling, and for kNN the held-out subject is only ≈ 1/10 of the
windows, so global and per-fold statistics are almost identical. We keep
per-fold scaling, which is correct by construction and matters on smaller data.

**A3 — sensor subsets** (`fig_sensors`)

| Sensors | kNN random | kNN LOSO | RF random | RF LOSO |
|---|---|---|---|---|
| All 23 channels | 0.999 | 0.905 | 0.999 | 0.954 |
| Chest accelerometer | 0.983 | 0.760 | 0.984 | 0.803 |
| Ankle unit | 0.998 | 0.688 | 0.999 | 0.811 |
| Arm unit | 0.987 | 0.744 | 0.988 | 0.748 |

With a single body location, the random split still reports ≈ 0.98–1.00,
while performance on unseen people drops to 0.69–0.81: a gap of up to
0.31. The redundancy of 23 channels partly hides the cross-subject problem.

## 2.4 Take-away

The preprocessing choices we tested (overlap, global scaling) inflate the score
by at most one point. The dominant source of optimism is **subject leakage**,
having the same person in training and test, which the random split
introduces regardless of preprocessing (5–31 points depending on the sensors).
This motivates the splitting study in §4.
