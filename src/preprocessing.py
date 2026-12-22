"""Segmentation into windows and per-window feature extraction.

Owner: Oula EL-LAABI.

Normalization is deliberately *not* done here: it lives inside the model
pipeline (see ``src/model.py``) so it is always fitted on training folds only.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data import CHANNELS


@dataclass
class WindowedData:
    """Windows plus the metadata needed by every splitting strategy."""
    X: np.ndarray          # (n_windows, size, n_channels) raw signal
    y: np.ndarray          # activity label of each window
    subject: np.ndarray    # subject id (groups for subject-aware CV)
    segment: np.ndarray    # id of the contiguous activity segment the window comes from
    start: np.ndarray      # start sample index in the original recording (temporal order)
    channels: list


def _segments(df: pd.DataFrame):
    """Yield contiguous runs of a single (subject, label) in recording order."""
    run_id = ((df["label"] != df["label"].shift()) | (df["subject"] != df["subject"].shift())
              | (df["t"].diff() != 1)).cumsum()
    for _, run in df.groupby(run_id, sort=False):
        yield run


def make_windows(df: pd.DataFrame, size: int, step: int, channels="all") -> WindowedData:
    """Slide fixed-size windows inside each activity segment.

    Windows never cross an activity boundary, so every window has a pure label.
    ``step < size`` creates overlapping windows: consecutive windows share
    ``size - step`` samples, which matters for leakage between train and test.
    """
    channels = CHANNELS if channels == "all" else list(channels)
    X, y, subj, seg, start = [], [], [], [], []
    for seg_id, run in enumerate(_segments(df)):
        values = run[channels].to_numpy(dtype=np.float32)
        for s in range(0, len(run) - size + 1, step):
            X.append(values[s:s + size])
            y.append(run["label"].iat[0])
            subj.append(run["subject"].iat[0])
            seg.append(seg_id)
            start.append(run["t"].iat[s])
    return WindowedData(np.stack(X), np.array(y), np.array(subj),
                        np.array(seg), np.array(start), channels)


_STATS = {
    "mean": lambda w: w.mean(axis=1),
    "std": lambda w: w.std(axis=1),
    "min": lambda w: w.min(axis=1),
    "max": lambda w: w.max(axis=1),
    "median": lambda w: np.median(w, axis=1),
    "iqr": lambda w: np.percentile(w, 75, axis=1) - np.percentile(w, 25, axis=1),
    "rms": lambda w: np.sqrt((w ** 2).mean(axis=1)),
}


def extract_features(windows: np.ndarray, statistics: list[str], channels: list[str]):
    """Compute per-channel statistics for every window.

    Returns the feature matrix (n_windows, n_channels * n_stats) and the
    feature names, e.g. ``ankle_acc_x__std``.
    """
    blocks, names = [], []
    for stat in statistics:
        blocks.append(_STATS[stat](windows))
        names += [f"{c}__{stat}" for c in channels]
    return np.hstack(blocks), names
