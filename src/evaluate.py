"""Splitting strategies and metrics.

Owner: Dina EL KETTANI.

Every splitter returns a list of ``(train_idx, test_idx)`` pairs over windows,
so all strategies can be compared with exactly the same model and features.

The strategies differ in *what* may be shared between train and test:
  random / stratified  same person AND neighbouring (overlapping) windows
  temporal             same person, but no shared samples (gap at the cut)
  subject_holdout      nothing: test people are never seen in training
  loso                 nothing, and every person is used once as the test set
"""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (LeaveOneGroupOut, StratifiedShuffleSplit,
                                     ShuffleSplit)

from src.preprocessing import WindowedData


def random_split(data: WindowedData, test_size: float, seed: int):
    """Window-level random split: overlapping neighbours can land on both sides.

    With 50 % overlap, a test window shares 64 of its 128 samples with the
    windows just before and after it, which are very likely in train.
    """
    return list(ShuffleSplit(1, test_size=test_size, random_state=seed).split(data.y))


def stratified_split(data: WindowedData, test_size: float, seed: int):
    """Window-level split preserving class proportions (same leakage risk).

    Classes are almost balanced after dropping label 0 (except jumping),
    so this behaves like ``random_split``; it is kept as the textbook default.
    """
    return list(StratifiedShuffleSplit(1, test_size=test_size, random_state=seed)
                .split(data.y, data.y))


def temporal_split(data: WindowedData, test_size: float, size: int):
    """Inside each activity segment: first part -> train, last part -> test.

    Training windows that overlap the first test window are dropped (a gap of
    ``size`` samples), otherwise the boundary would leak shared samples.
    """
    train, test = [], []
    for seg in np.unique(data.segment):
        idx = np.where(data.segment == seg)[0]
        idx = idx[np.argsort(data.start[idx])]
        cut = int(len(idx) * (1 - test_size))
        if cut == 0 or cut == len(idx):
            continue
        boundary = data.start[idx[cut]]
        train += [i for i in idx[:cut] if data.start[i] + size <= boundary]
        test += list(idx[cut:])
    return [(np.array(train), np.array(test))]


def subject_holdout_split(data: WindowedData, holdout_subjects: list[int]):
    """Train on some subjects, test on subjects never seen in training.

    A single hold-out is honest but noisy: the score depends on *which* people
    are held out (Exp B4 compares every pair of subjects).
    """
    test_mask = np.isin(data.subject, holdout_subjects)
    return [(np.where(~test_mask)[0], np.where(test_mask)[0])]


def loso_split(data: WindowedData):
    """Leave-One-Subject-Out: 10 folds, each testing on one unseen person.

    Equivalent to GroupKFold with groups = subject and n_splits = 10. The std
    over folds measures how much the score varies from one new person to another.
    """
    return list(LeaveOneGroupOut().split(data.y, groups=data.subject))


def get_splits(strategy: str, data: WindowedData, config: dict):
    ev, seed = config["evaluation"], config["seed"]
    if strategy == "random":
        return random_split(data, ev["test_size"], seed)
    if strategy == "stratified":
        return stratified_split(data, ev["test_size"], seed)
    if strategy == "temporal":
        return temporal_split(data, ev["test_size"], config["windowing"]["size"])
    if strategy == "subject_holdout":
        return subject_holdout_split(data, ev["holdout_subjects"])
    if strategy == "loso":
        return loso_split(data)
    raise ValueError(f"Unknown split strategy: {strategy}")


def compute_metrics(y_true, y_pred) -> dict:
    """Accuracy and macro-F1 (each activity weighs the same, including jumping)."""
    return {"accuracy": accuracy_score(y_true, y_pred),
            "f1_macro": f1_score(y_true, y_pred, average="macro")}
