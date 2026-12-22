# Human Activity Recognition — Data Splitting and Cross-Subject Generalization

Integrated Project (Machine Learning, IA-4A, 2026/2027) — Subject 15.
Team: Oula EL-LAABI, Dina EL KETTANI, Haidala LAAROUSSI. Supervisor: Anas Knari.

We study how the evaluation protocol (random, stratified, temporal, subject-based
splits, Leave-One-Subject-Out) changes the measured performance of classical
classifiers on the MHEALTH wearable-sensor dataset, and how overlapping windows,
global normalization and tuning on the test set inflate those estimates.

## Team and contributions

This project is a collective work: the three of us designed the shared pipeline together,
discussed every result and share the conclusions. The table shows who was **mainly
responsible** for each part, so that each part has a clear point of contact.

| | Oula EL-LAABI | Dina EL KETTANI | Haidala LAAROUSSI |
|---|---|---|---|
| **Topic** | Data, preprocessing and its leakage | Splitting strategies and evaluation | Models, tuning, final model and protocol |
| **Code** | `src/data.py`, `src/preprocessing.py` | `src/evaluate.py` | `src/model.py`, `src/train.py`, `main.py`, `test.py`, `configs/config.yaml` |
| **Experiments** | EDA (`experiments/eda.py`), **A** (`experiments/exp_preprocessing_leakage.py`) | **B** (`experiments/exp_splits.py`) | **C** (`experiments/exp_tuning.py`) |
| **Results** | `eda_summary.csv`, `exp_overlap.csv`, `exp_normalization.csv`, `exp_sensors.csv` | `exp_splits*.csv`, `exp_loso_*.csv`, `exp_holdout_pairs.csv` | `exp_tuning*.csv`, `exp_personalized*.csv`, `cv_loso_logreg.json`, `models/best_model.pkl` |
| **Figures** | `fig_eda_*.png`, `fig_overlap.png`, `fig_sensors.png` | `fig_splits.png`, `fig_loso_subjects.png`, `fig_confusion_loso.png` | `fig_tuning.png`, `fig_personalized.png` |
| **Report** | §2 Preprocessing (`docs/report_section2_preprocessing.md`) | §4 Evaluation (`docs/report_section4_evaluation.md`) | §3 Models (`docs/report_section3_models.md`) |
| **Key finding** | Overlap and global scaling leak < 1 point; one sensor location: 0.998 → 0.688 | Random split 0.996–1.000 vs LOSO 0.902–0.956; hold-out 9–10 is the easiest pair | Tuning on test: ≤ 1.4 points; final model logistic regression, LOSO 0.955 ± 0.044 |

**Shared by the whole team:** Experiment D after the supervision meeting
(`experiments/exp_extra.py`, `results/extra_*.csv`, `fig_class_balance.png`,
`fig_correlation.png`, `fig_importance.png`, `fig_models.png`,
`docs/report_extra_analyses.md`), the notebook `notebooks/demo.ipynb`, `src/utils.py`,
this README, the report §1 and §5, and the slides.

Each code file states its owner at the top of its docstring.

## Dataset

[MHEALTH](https://archive.ics.uci.edu/dataset/319/mhealth+dataset) (UCI): **10 subjects**
(one log file each) wearing **3 sensors** sampled at **50 Hz**, which give **23 signal channels**:

| Body location | Sensors | Channels |
|---|---|---|
| Chest | accelerometer (3 axes) + 2-lead ECG | 5 |
| Left ankle | accelerometer, gyroscope, magnetometer (3 axes each) | 9 |
| Right lower arm | accelerometer, gyroscope, magnetometer (3 axes each) | 9 |

Each row also carries an activity label: **12 activities** (standing, sitting, lying,
walking, climbing stairs, waist bends, arm elevation, crouching, cycling, jogging,
running, jumping) or 0 for unlabeled transitions. 1,215,745 rows in total.

## Pipeline

1. **Cleaning** — no missing, infinite or duplicated values and no constant channel
   (checked in Exp D1); rows with label 0 (transitions, 72 %) are removed → 343,195 rows.
2. **Windowing** — 128 samples (2.56 s), step 64 (50 % overlap), inside each activity
   segment so that a window never mixes two activities → 5,223 windows.
3. **Features** — 7 statistics per channel (mean, std, min, max, median, IQR, RMS)
   → 23 × 7 = **161 features** per window.
4. **Scaling** — `StandardScaler` inside the scikit-learn `Pipeline`, so it is always
   fitted on the training part only.
5. **Models** — k-nearest neighbours, logistic regression, SVM (RBF kernel) and random
   forest, plus LDA and QDA with shrinkage (Gaussian discriminant analysis, Exp D);
   all six are covered in Prof. Moukafih's course.
6. **Evaluation** — macro F1 (main metric: every activity weighs the same; jumping is
   only 2.9 % of the windows), accuracy, and ROC-AUC in Exp D. Hyperparameters are tuned
   by `GridSearchCV` with `GroupKFold` on the training subjects only (nested CV).

## Experiments

| Exp | Owner | Script | Question |
|---|---|---|---|
| EDA | Oula | `experiments/eda.py` | Label coverage, activity durations, raw signals (choice of window) |
| **A** | **Oula EL-LAABI** | `experiments/exp_preprocessing_leakage.py` | Does preprocessing leak? Window overlap (0 / 50 / 75 %), scaler fitted on all data vs per fold, sensor subsets (kNN, random forest) |
| **B** | **Dina EL KETTANI** | `experiments/exp_splits.py` | How does the split change the score? Random, stratified, temporal, subject hold-out, LOSO × 4 models; per-subject LOSO, confusion matrix, every hold-out pair |
| **C** | **Haidala LAAROUSSI** | `experiments/exp_tuning.py` | Does tuning on the test person inflate the score (nested vs tuned-on-test vs oracle)? Personalized vs general model; choice of the final model |
| **D** | Team (supervision meeting) | `experiments/exp_extra.py` | Data cleaning, class balance, feature correlation and redundancy filter, feature importance, LDA / QDA, ROC-AUC, train-test gap (overfitting) |

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.12 / 3.14 and scikit-learn 1.9.1 / 1.10. QDA's `solver` argument
(Exp D only) needs a recent scikit-learn; every other script also runs on older versions.

Download the dataset from UCI (https://archive.ics.uci.edu/dataset/319/mhealth+dataset)
and extract it so that the files are in `data/raw/MHEALTHDATASET/mHealth_subject*.log`.

## Usage

```bash
python main.py                 # nested evaluation (strategy from config) + train & save final model
python main.py --skip-cv       # train and save the final model only
python test.py                 # inference on an unseen subject with models/best_model.pkl
python test.py --log data/raw/MHEALTHDATASET/mHealth_subject10.log

python -m experiments.eda                        # EDA
python -m experiments.exp_preprocessing_leakage  # A  preprocessing leakage
python -m experiments.exp_splits                 # B  split strategies
python -m experiments.exp_tuning                 # C  tuning leakage, final model
python -m experiments.exp_extra                  # D  supervision-meeting points
# B, C and D accept --plot-only to redraw their figures from results/
```

**Notebook walkthrough:** `notebooks/demo.ipynb` (also runs on Google Colab: it clones the repo and downloads MHEALTH from UCI) reproduces the pipeline, the random-vs-LOSO result, the final model and `test.py` in about one minute, and shows the results of every experiment.

All settings (window size/step, features, split strategy, hyperparameter grids,
paths) are in `configs/config.yaml`.

## Results (seed 42, macro-F1)

| Question | Answer | Source |
|---|---|---|
| Is the data clean? | 0 missing, 0 infinite, 0 duplicated values; only label 0 (72 %) removed | `results/extra_data_quality.csv` |
| Does the split change the score? | Random split 0.996–1.000 for every model; LOSO 0.902–0.956 | `results/exp_splits.csv` |
| Window overlap / global scaling leak? | < 1 point | `results/exp_overlap.csv`, `exp_normalization.csv` |
| Tuning on the test person? | +0.2 to +1.4 points at most (oracle per person) | `results/exp_tuning.csv` |
| Same person in train and test? | random split 4 to 9 points above LOSO: the main leak | `results/exp_splits.csv` |
| With a single sensor location? | The gap explodes: ankle only, kNN 0.998 (random) vs 0.688 (LOSO) | `results/exp_sensors.csv` |
| Is the hold-out on subjects 9–10 representative? | No: easiest pair for every model (0.97–1.00 vs down to 0.82) | `results/exp_holdout_pairs.csv` |
| Do LDA / QDA do better? | LDA 0.941, QDA 0.890 (unregularized QDA cannot be fitted: 161 correlated features, few jumping windows) | `results/extra_models.csv` |
| Redundant features? | 223 pairs with \|r\| > 0.9; dropping \|r\| > 0.95 (161 → 111 features) keeps F1 at 0.956 | `results/extra_correlation.csv` |
| Which sensors matter? | Ankle 47 %, arm 33 %, chest acc. 20 %, ECG 0.2 % (random forest importance) | `results/extra_importance.csv` |
| Is ROC-AUC a better metric here? | No: 0.97–0.999 for every model, it saturates; macro F1 separates them | `results/extra_models.csv` |
| Overfitting? | F1 0.97–1.00 on training subjects vs 0.89–0.96 on the unseen one (gap 4–10 points) | `results/extra_models.csv` |

**Final model: logistic regression** (`C = 1`, StandardScaler in the pipeline),
LOSO macro-F1 **0.955 ± 0.044** (worst subject 0.889). It is tied with SVM
(0.956 ± 0.044, worst subject 0.889); random forest has the same mean (0.954)
but a weaker worst case (0.854). Among equivalent models we keep the simplest:
linear, one hyperparameter, fastest to train and interpretable. With fixed
hyperparameters (Exp C2) it is also the best general model (0.955) and the best
general + own-data model (0.999).

**Recommended protocol.**
- *General-purpose HAR (new users):* report LOSO (or GroupKFold by subject),
  with hyperparameters tuned by an inner GroupKFold on training subjects only
  (nested CV), scaler fitted inside the pipeline. Report mean, std and the worst subject.
- *Personalized HAR (the user provides labelled data):* split each person's
  recording in time (beginning → train, end → test, with a gap), never at
  random over overlapping windows. Adding the user's own data to a general
  model gives 0.996–0.999 in our tests (same recording session, so optimistic).
- Never report a random window-level split, and never a single subject hold-out alone.

`test.py` runs on subjects 9 and 10, which `main.py` keeps out of training
(F1 1.000 and 0.993). They are the easiest subjects (Exp B4): the LOSO score
above is the honest estimate for a new user.

## Structure

| Path | Purpose |
|---|---|
| `main.py` | Training entry point: features → nested LOSO evaluation → final model → `.pkl` |
| `test.py` | Inference on a raw recording never seen in training |
| `configs/config.yaml` | Every parameter: windows, features, split, hyperparameter grids, paths |
| `src/data.py` | Load raw MHEALTH logs, channel and activity names |
| `src/preprocessing.py` | Windowing inside activity segments, feature extraction |
| `src/model.py` | Scaler + classifier pipelines for the 6 classifiers, search spaces |
| `src/train.py` | Nested CV (GroupKFold inner loop), final training |
| `src/evaluate.py` | Splitting strategies and metrics |
| `src/utils.py` | Config, seeding, persistence |
| `experiments/` | One script per experiment (EDA, A, B, C, D) |
| `notebooks/demo.ipynb` | Walkthrough of the whole project (local or Google Colab) |
| `results/` | CSV/JSON results and figures used in the report |
| `models/best_model.pkl` | Final model (logistic regression) used by `test.py` |
| `docs/` | Subject and requirements checklist, work plan, report section drafts |
| `data/raw/` | MHEALTH logs (not versioned, see Installation) |
