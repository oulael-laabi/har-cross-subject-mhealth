# Human Activity Recognition — Data Splitting and Cross-Subject Generalization

Integrated Project (Machine Learning, IA-4A, 2026/2027) — Subject 15.
Team: Oula EL-LAABI, Dina EL KETTANI, Haidala LAAROUSSI. Supervisor: Anas Knari.

We study how the evaluation protocol (random, stratified, temporal, subject-based
splits, Leave-One-Subject-Out) changes the measured performance of classical
classifiers on the MHEALTH wearable-sensor dataset, and how overlapping windows,
global normalization and tuning on the test set inflate those estimates.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the dataset from UCI (https://archive.ics.uci.edu/dataset/319/mhealth+dataset)
and extract it so that the files are in `data/raw/MHEALTHDATASET/mHealth_subject*.log`.

## Usage

```bash
python main.py                 # nested evaluation (strategy from config) + train & save final model
python main.py --skip-cv       # train and save the final model only
python test.py                 # inference on an unseen subject with models/best_model.pkl
python test.py --log data/raw/MHEALTHDATASET/mHealth_subject10.log

python -m experiments.eda
python -m experiments.exp_splits
python -m experiments.exp_preprocessing_leakage
python -m experiments.exp_tuning
python -m experiments.exp_extra
```

**Notebook walkthrough:** `notebooks/demo.ipynb` (also runs on Google Colab: it clones the repo and downloads MHEALTH from UCI) reproduces the pipeline, the random-vs-LOSO result, the final model and `test.py` in about one minute, and shows the results of every experiment.

All settings (window size/step, features, split strategy, hyperparameter grids,
paths) are in `configs/config.yaml`.

## Results (seed 42, macro-F1)

| Question | Answer | Source |
|---|---|---|
| Does the split change the score? | Random split 0.996–1.000 for every model; LOSO 0.902–0.956 | `results/exp_splits.csv` |
| Window overlap / global scaling leak? | < 1 point | `results/exp_overlap.csv`, `exp_normalization.csv` |
| Tuning on the test person? | +0.2 to +1.4 points at most (oracle per person) | `results/exp_tuning.csv` |
| Same person in train and test? | random split 4 to 9 points above LOSO: the main leak | `results/exp_splits.csv` |
| Is the hold-out on subjects 9–10 representative? | No: easiest pair for every model (0.97–1.00 vs down to 0.82) | `results/exp_holdout_pairs.csv` |
| Do LDA / QDA do better? | LDA 0.941, QDA 0.890 (unregularized QDA cannot be fitted: 161 correlated features, few jumping windows) | `results/extra_models.csv` |
| Redundant features? | 223 pairs with \|r\| > 0.9; dropping \|r\| > 0.95 (161 → 111 features) keeps F1 at 0.956 | `results/extra_correlation.csv` |
| Which sensors matter? | Ankle 47 %, arm 33 %, chest acc. 20 %, ECG 0.2 % (random forest importance) | `results/extra_importance.csv` |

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
| `src/data.py` | Load raw MHEALTH logs, channel and activity names |
| `src/preprocessing.py` | Windowing inside activity segments, feature extraction |
| `src/model.py` | Scaler + classifier pipelines, search spaces |
| `src/train.py` | Nested CV (GroupKFold inner loop), final training |
| `src/evaluate.py` | Splitting strategies and metrics |
| `src/utils.py` | Config, seeding, persistence |
| `experiments/` | One script per experiment axis |
| `results/` | CSV/JSON results and figures used in the report |
