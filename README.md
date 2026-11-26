# Human Activity Recognition — Data Splitting and Cross-Subject Generalization

Integrated Project (Machine Learning, IA-4A, 2026/2027) — Subject 15.
Team: Oula EL-LAABI, Dina EL KETTANI, Haidala LAAROUSSI. Supervisor: Anass Knari.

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
```

All settings (window size/step, features, split strategy, hyperparameter grids,
paths) are in `configs/config.yaml`.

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
