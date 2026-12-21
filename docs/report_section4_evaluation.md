# §4 Evaluation and results — draft (Dina)

*Numbers come from `python -m experiments.exp_splits` (seed 42, seeds 42–46 for the
repeated splits). Every model is tuned with GridSearchCV + GroupKFold on the
training subjects only (src/train.py), so only the outer split changes.
Figures in `results/`.*

## 4.1 Protocol

Same 5,223 windows (128 samples, step 64), same 161 features, same four models
(kNN, logistic regression, SVM, random forest). Five splitting strategies, ordered
from the most to the least "shared" between train and test:

| Strategy | What train and test can share | Number of evaluations |
|---|---|---|
| Random (70/30) | same person + overlapping neighbour windows | 5 seeds |
| Stratified (70/30) | same, with class proportions preserved | 5 seeds |
| Temporal | same person, no shared samples (gap at the cut) | 1 |
| Hold-out subjects 9–10 | nothing | 1 |
| LOSO | nothing; each person is the test set once | 10 subjects |

## 4.2 B1–B2: the split decides the score (`exp_splits.csv`, `fig_splits.png`)

| Model | Random | Stratified | Temporal | Hold-out 9–10 | LOSO (mean ± std, min) |
|---|---|---|---|---|---|
| kNN | 0.996 | 0.996 | 0.975 | 0.973 | 0.902 ± 0.083, min 0.704 |
| Logistic reg. | 0.999 | 0.999 | 0.997 | 0.996 | 0.955 ± 0.044, min 0.889 |
| SVM | 0.998 | 0.999 | 0.995 | 0.997 | 0.956 ± 0.044, min 0.889 |
| Random forest | 1.000 | 1.000 | 0.998 | 1.000 | 0.954 ± 0.053, min 0.854 |

- Every window-level split gives **0.996–1.000** for every model: on these numbers
  the four models cannot be told apart, and the task looks solved.
- With LOSO the score drops by **4 to 9 points** (kNN: 0.996 → 0.902).
- **Temporal ≈ random.** The temporal split removes shared samples but keeps the
  same person on both sides, and the score barely moves. Together with Exp A
  (overlap < 1 point), this shows the leak is the *person*, not the overlap.
- **Stratified ≈ random**: after dropping label 0 the classes are almost balanced,
  so stratification changes nothing here.
- **B2 — false confidence.** Across 5 seeds the std of the random split is
  0.000–0.003; across LOSO subjects it is 0.044–0.083, i.e. 20 to 40 times larger.
  A random split not only overestimates the score, it also hides the variability
  a new user will experience.

## 4.3 B3: who is hard, and what is confused (`exp_loso_subjects.csv`, `fig_loso_subjects.png`, `fig_confusion_loso.png`)

- **Hardest subject: S6** (mean F1 over the 4 models 0.867). The single worst
  case is **S8 with kNN (0.704)**, while random forest scores 0.998 on the same
  person: kNN relies on raw distances in feature space and suffers most when a
  person moves differently.
- Easiest: S7 and S10 (0.999), S9 (0.992).
- Pooled LOSO confusion matrix (SVM, best LOSO model): almost all errors are
  **jogging ↔ running** (21 % of jogging windows predicted as running, 13 % the
  other way). Small residual confusions: climbing stairs → walking (4 %),
  crouching → climbing stairs (4 %), jumping → jogging (4 %).
- For S6 the SVM predicts **all 47 jogging windows as running**: S6 jogs at an
  intensity that looks like the others' running. This is inter-subject
  variability that no window-level split can reveal.

## 4.4 B4: a single hold-out depends on who is held out (`exp_holdout_pairs.csv`)

| Held-out pair | kNN | Logistic reg. | SVM | Random forest |
|---|---|---|---|---|
| 1, 2 | 0.847 | 0.883 | 0.929 | 0.971 |
| 3, 4 | 0.913 | 0.931 | 0.919 | 0.940 |
| 5, 6 | 0.820 | 0.957 | 0.956 | 0.918 |
| 7, 8 | 0.880 | 0.968 | 0.962 | 0.990 |
| **9, 10** (config default) | **0.973** | **0.996** | **0.997** | **1.000** |

Subjects 9 and 10 are the **easiest pair for every model**. Reporting only this
hold-out would claim 0.97–1.00 on unseen people, while other pairs give as low
as 0.82 (kNN) or 0.88 (logistic regression). A subject hold-out avoids the
leak, but one split is too noisy; LOSO averages over every person.

## 4.5 Take-away

The evaluation protocol changes the conclusion more than the choice of model.
For a general-purpose HAR system (new users), only subject-aware evaluation
(LOSO or GroupKFold) measures what we want; it gives **~0.955 for logistic
regression, SVM and random forest** (differences within one std) and 0.902
for kNN, with some users around 0.85–0.89.
