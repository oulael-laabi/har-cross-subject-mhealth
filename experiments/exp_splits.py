"""Experiment B (owner: Dina) — how the splitting strategy changes the estimate.

Same features, same models; only the split changes:
random, stratified, temporal, subject_holdout, loso.

Run from the project root:  python -m experiments.exp_splits
Output: results/exp_splits.csv  (strategy, model, f1_mean, f1_std, worst_subject_f1)

TODO (Dina):
  - loop over strategies x models (knn, logreg, svm, random_forest)
  - for loso, also keep the per-subject F1 (which person is hardest, and why?)
  - repeat random/stratified with several seeds to get a std
  - plot: bar chart of F1 per strategy, one bar group per model
"""
from main import build_features
from src.evaluate import get_splits
from src.train import cross_validate, summarize
from src.utils import load_config


def run() -> None:
    config = load_config()
    data, X, _ = build_features(config)
    for strategy in ["random", "temporal", "loso"]:
        results = cross_validate("knn", X, data.y, data.subject,
                                 get_splits(strategy, data, config), config)
        print(strategy, summarize(results))


if __name__ == "__main__":
    run()
