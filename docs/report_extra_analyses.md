# Additional analyses (Experiment D) — draft text for the report

Points raised at the supervision meeting. Script: `experiments/exp_extra.py`
(`python -m experiments.exp_extra`, about 15 min). All numbers below come from
`results/extra_*.csv`.

## Data cleaning and class balance (→ §2 Preprocessing)

The raw recordings (1,215,745 rows, 23 channels, 10 subjects) contain **no missing
or infinite values, no duplicated rows and no constant channel**, so cleaning
reduces to removing label 0 (transitions between activities, 872,550 rows = 72 %).
The 343,195 labeled rows give 5,223 windows of 2.56 s (50 % overlap).

The classes are balanced by the acquisition protocol (each activity lasts about
one minute per subject, i.e. 429–470 windows, ≈ 9 % each), **except jumping**,
which lasts 20 s per subject (150 windows, 2.9 %). This is expected, not an error;
we therefore report macro F1, where every activity weighs the same, rather than
accuracy alone (Figure `fig_class_balance.png`).

## Feature correlation and elimination (→ §2 Feature engineering)

Several statistics of the same channel carry almost the same information:
**223 of the 12,880 feature pairs have |r| > 0.9** (84 above 0.95). The strongest
pairs are std vs RMS of the magnetometers (r ≈ 0.9999; RMS² = mean² + std²,
so when the mean varies little across windows RMS follows std) and mean vs median of the gyroscopes (r ≈ 0.997). Magnetometer
and accelerometer channels are also correlated across body locations
(`fig_correlation.png`).

We tested whether removing redundant features helps. A greedy filter (keep a
feature unless |r| exceeds a threshold with one already kept) was fitted on the
training subjects of each LOSO fold only, then the final logistic regression
(C = 1) was retrained:

| Filter | Features kept (mean) | LOSO macro F1 | Worst subject |
|---|---|---|---|
| none | 161 | 0.954 ± 0.045 | 0.883 |
| \|r\| > 0.95 | 111 | 0.956 ± 0.040 | 0.889 |
| \|r\| > 0.90 | 84 | 0.943 ± 0.049 | 0.880 |
| \|r\| > 0.80 | 59 | 0.933 ± 0.048 | 0.875 |

Removing near-duplicates (|r| > 0.95) costs nothing (+0.002, within noise) and
removes 30 % of the features; removing more hurts. We keep all 161 features in
the final model, because regularized models (logistic regression with L2,
LDA with shrinkage) handle the redundancy, but the 111-feature version would be
the choice for a lighter embedded model.

## Feature importance (→ §3 or §5)

Random forest impurity importance (fitted on all windows; descriptive only):
the **left ankle carries 47 % of the importance, the right lower arm 33 %, the
chest accelerometer 20 % and the ECG 0.2 %**. The ECG measures the heart, not the
movement, so the model ignores it. The most important single features are
`ankle_mag_x__rms`, `ankle_acc_y__mean` and `ankle_acc_y__rms`; by statistic,
std and RMS (signal energy, 20 % each) matter more than min / max / median
(11–12 % each). This agrees with Experiment A3: the chest accelerometer alone
generalizes much worse than all sensors (`fig_importance.png`).

Caveat: impurity importance is biased toward correlated groups and is not a
generalization test; the sensor-subset ablation (A3) is the causal evidence.

## LDA and QDA, AUC, overfitting (→ §3 Models, §4 Evaluation)

LDA and QDA (Gaussian discriminant analysis, lecture 4 of the course) were
added with the same protocol as the four other models
(LOSO outside, GroupKFold tuning on training subjects inside). For each model we
also report ROC-AUC (macro, one-vs-rest on predicted probabilities) and the
macro F1 on the training subjects:

| Model | LOSO macro F1 | Worst subject | ROC-AUC | F1 on training subjects | Gap |
|---|---|---|---|---|---|
| kNN | 0.902 ± 0.083 | 0.704 | 0.969 | 1.000 | 0.098 |
| Logistic regression | 0.955 ± 0.044 | 0.889 | 0.999 | 1.000 | 0.045 |
| SVM (RBF) | 0.956 ± 0.044 | 0.889 | 0.998 | 0.998 | 0.042 |
| Random forest | 0.954 ± 0.053 | 0.854 | 0.998 | 1.000 | 0.046 |
| LDA (shrinkage) | 0.941 ± 0.050 | 0.880 | 0.999 | 0.995 | 0.053 |
| QDA (shrinkage) | 0.890 ± 0.085 | 0.746 | 0.995 | 0.972 | 0.082 |
| QDA, no regularization | cannot be fitted | | | | |

- **QDA without regularization cannot even be trained**: it estimates one
  161 × 161 covariance matrix per activity, but jumping has only 90–150 windows
  in a training fold and the features are strongly correlated (see above), so
  the class covariances are not full rank. With shrinkage it trains, but stays
  the weakest model with kNN: too many parameters for 10 people.
  LDA shares one covariance across the 12 classes and does much better (0.941).
- **AUC is very high for every model (0.97–0.999) even when F1 is not.** AUC
  measures whether the true activity gets a higher probability than the others
  (ranking); F1 measures the final decision. With 12 balanced classes and very
  separable activities, AUC saturates and no longer discriminates between
  models; macro F1 (and the worst subject) remains our main metric.
- **Overfitting.** Every model is near-perfect on the people it has seen
  (F1 ≈ 0.97–1.00) and loses 4–10 points on a new person. The gap measures
  overfitting to the training subjects. It is not fully comparable across models
  (kNN with distance weights and unpruned random forests score ≈ 1.000 on
  training data by construction), but the ranking is consistent with the
  LOSO scores. The same phenomenon explains the random-split score of 0.999
  (Experiment B): windows of the test set come from people already seen.

The final model is unchanged: logistic regression (C = 1), tied with SVM and
random forest, chosen for simplicity.
