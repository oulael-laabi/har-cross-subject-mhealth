"""Experiment C (owner: Haidala) — hyperparameter tuning leakage and final protocol.

C1. Tuning on the test set: pick the best grid point by its LOSO *test* score
    (leaky) vs nested CV (GridSearchCV with GroupKFold on training subjects only,
    already in src/train.py). Report the optimism = leaky - nested.
C2. Personalized vs general-purpose recognition:
    - personalized: train and test on the same person (temporal split inside one subject)
    - general: LOSO (person never seen)
    Recommend which protocol to report for each use case.

Run from the project root:  python -m experiments.exp_tuning
Output: results/exp_tuning.csv, results/exp_personalized_vs_general.csv

TODO (Haidala): implement C1 and C2 with the shared functions in src/.
"""


def run() -> None:
    raise NotImplementedError("Experiment C — see module docstring")


if __name__ == "__main__":
    run()
