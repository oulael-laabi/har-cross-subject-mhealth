# §3 Models, hyperparameters and protocol — draft (Haidala)

*Numbers come from `python -m experiments.exp_tuning` and `python main.py`
(seed 42). Figures in `results/`.*

## 3.1 Models and search spaces

Four classical classifiers from Prof. Moukafih's course (LDA and QDA, from the
Gaussian discriminant analysis lecture, are compared in Experiment D), each in a
`StandardScaler -> classifier` pipeline (src/model.py), so the scaler is fitted
on training data only. Search spaces (configs/config.yaml):

| Model | Course | Grid | Size |
|---|---|---|---|
| kNN | Lecture 1 | k ∈ {3, 5, 9, 15}, weights ∈ {uniform, distance} | 8 |
| Logistic regression | Lecture 3 | C ∈ {0.01, 0.1, 1, 10} | 4 |
| SVM (RBF) | SVM lecture | C ∈ {0.1, 1, 10}, γ ∈ {scale, 0.01, 0.001} | 9 |
| Random forest | Trees & ensembles | n_estimators ∈ {100, 300}, max_depth ∈ {None, 10, 20} | 6 |

Tuning is always **nested**: GridSearchCV with a 3-fold GroupKFold over the
*training subjects* (src/train.py), scored by macro-F1. The test subject never
takes part in the choice. Most frequent choices across the 10 LOSO folds:
k = 3 with distance weighting, C = 1 (logistic regression), C = 1 and γ = 0.001
(SVM), 100 trees with max_depth = 10 (random forest).

## 3.2 C1: how much does tuning on the test set inflate the score? (`exp_tuning.csv`, `fig_tuning.png`)

Outer loop = LOSO. For each test person we also scored every grid point
directly on that person, which lets us simulate two leaky practices.

| Model | Nested (correct) | Tuned on test (one config) | Best config per test person |
|---|---|---|---|
| kNN | 0.902 ± 0.083 | 0.906 (+0.004) | 0.916 (+0.014) |
| Logistic reg. | 0.955 ± 0.045 | 0.954 (−0.001) | 0.958 (+0.004) |
| SVM | 0.956 ± 0.044 | 0.952 (−0.004) | 0.960 (+0.004) |
| Random forest | 0.954 ± 0.053 | 0.956 (+0.001) | 0.956 (+0.002) |

- Even the most optimistic version (the best configuration chosen *for each
  test person*) gains **at most 1.4 points** (kNN) and less than half a point
  for the other models.
- "Tuned on test" with a single configuration can even be slightly *below*
  nested CV: nested CV may pick a different configuration in each fold, while
  one configuration has to work for all ten people.
- Why so small: the grids are small, and these models are not very sensitive
  to their hyperparameters on these features. The leak is real (it is never
  allowed) but it is **an order of magnitude smaller than the subject leak**
  (4 to 9 points, §4).

## 3.3 C2: personalized vs general-purpose model (`exp_personalized_summary.csv`, `fig_personalized.png`)

For each subject the test set is fixed: the last 30 % of each of its activity
segments (temporal split with a gap). Only the training data changes.

| Model | Personalized (own 70 %) | General (9 other subjects) | General + own 70 % |
|---|---|---|---|
| kNN | 0.975 ± 0.032 | 0.903 ± 0.087 (min 0.682) | 0.996 ± 0.006 |
| Logistic reg. | 0.992 ± 0.011 | 0.955 ± 0.045 (min 0.889) | 0.999 ± 0.002 |
| SVM | 0.980 ± 0.030 | 0.954 ± 0.049 (min 0.889) | 0.998 ± 0.005 |
| Random forest | 1.000 ± 0.000 | 0.949 ± 0.057 (min 0.844) | 0.998 ± 0.003 |

- About 8 minutes of a person's own labelled data (70 % of ~1 min per
  activity) beat a model trained on 9 other people: **+2.6 to +7.2 points**.
- The best option is to combine both: general + own data reaches 0.996–0.999
  with almost no variation between people.
- Caution: the personalized test windows come from the **same recording
  session** as the training windows (same day, same sensor placement), so
  these scores are optimistic for a real personalized system used on other days.

## 3.4 C3: final model and recommended protocol

**Final model: logistic regression (C = 1).** LOSO 0.955 ± 0.044, worst subject
0.889. It is tied with SVM (0.956 ± 0.044, worst subject 0.889); random forest
has the same mean (0.954) but a weaker worst case (0.854). Since the scores are
equivalent within noise, we keep the simplest model: linear, a single
hyperparameter, fastest to train, and interpretable (one weight per feature and
class). With fixed hyperparameters (C2) it is also the best general model
(0.955) and the best general + own-data model (0.999).
Limitation: the final model is chosen by comparing outer LOSO scores, a mild
selection effect of the same kind as C1; it is negligible here (differences
below 0.002 between the three best models). `main.py` trains it on subjects 1–8;
`test.py` gives F1 1.000 on subject 9 and 0.993 on subject 10 (the easiest
pair, see §4.4, so the LOSO value is the one to report).

| Use case | What to report | How |
|---|---|---|
| General-purpose HAR (new users) | LOSO mean ± std + worst subject | nested CV, GroupKFold by subject, scaler in the pipeline |
| Personalized HAR (user gives labelled data) | temporal split inside each person | beginning → train, end → test, with a gap; ideally on another day |
| Never | random window-level split, single subject hold-out, tuning on test | — |
