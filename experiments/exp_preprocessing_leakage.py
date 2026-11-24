"""Experiment A (owner: Oula) — leakage coming from preprocessing choices.

A1. Window overlap: step = size (0%), size/2 (50%), size/4 (75%).
    Compare random split vs LOSO for each overlap level: the random-split score
    should rise with overlap (neighbouring windows share samples across train/test),
    while LOSO should barely move.
A2. Normalization: StandardScaler fitted on ALL windows before splitting
    (leaky) vs inside the Pipeline on training folds only (correct, src/model.py).
A3. (optional) Sensor subsets: all channels vs chest only vs arm only, to show
    when the leakage gap becomes large.

Run from the project root:  python -m experiments.exp_preprocessing_leakage
Output: results/exp_overlap.csv, results/exp_normalization.csv

TODO (Oula): implement A1 and A2 with the shared functions in src/.
"""


def run() -> None:
    raise NotImplementedError("Experiment A — see module docstring")


if __name__ == "__main__":
    run()
