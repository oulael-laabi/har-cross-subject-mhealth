"""Exploratory data analysis (owner: Oula EL-LAABI) — facts that justify the preprocessing.

1. How much of each recording is labeled, and how long each activity lasts.
2. Whether each activity is one contiguous block per subject (matters for
   windowing and for temporal splits).
3. What the raw signals look like, to choose the window length.

Run from the project root:  python -m experiments.eda
Outputs: results/eda_summary.csv, results/fig_eda_durations.png,
         results/fig_eda_signals.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import ACTIVITIES, load_dataset
from src.utils import load_config, resolve

BAR_COLOR = "#2a78d6"
SIGNAL_ACTIVITIES = [1, 4, 10, 12]        # standing, walking, jogging, jumping
SIGNAL_SECONDS = 5


def label_summary(raw: pd.DataFrame, fs: int) -> pd.DataFrame:
    """Per activity: rows, seconds, share of the recording, contiguous blocks per subject."""
    blocks = ((raw["label"] != raw["label"].shift()) | (raw["subject"] != raw["subject"].shift())).cumsum()
    n_blocks = raw.assign(block=blocks).groupby(["label", "subject"])["block"].nunique()
    per_subject = raw.groupby(["label", "subject"]).size()
    summary = pd.DataFrame({
        "rows": raw.groupby("label").size(),
        "share_pct": 100 * raw.groupby("label").size() / len(raw),
        "seconds_per_subject_mean": per_subject.groupby("label").mean() / fs,
        "seconds_per_subject_min": per_subject.groupby("label").min() / fs,
        "blocks_per_subject_max": n_blocks.groupby("label").max(),
    })
    summary.insert(0, "activity", ["null (label 0)"] + [ACTIVITIES[i] for i in summary.index[1:]])
    return summary.round(2)


def plot_durations(summary: pd.DataFrame, path) -> None:
    """Horizontal bars: mean seconds of each activity per subject (label 0 excluded)."""
    s = summary.drop(index=0).sort_values("seconds_per_subject_mean")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(s["activity"], s["seconds_per_subject_mean"], color=BAR_COLOR, height=0.6)
    for y, v in enumerate(s["seconds_per_subject_mean"]):
        ax.text(v + 1, y, f"{v:.0f} s", va="center", fontsize=8, color="#333333")
    ax.set_xlabel("Mean duration per subject (s)")
    ax.set_title(f"Activity durations — label 0 removed ({summary.loc[0, 'share_pct']:.0f} % of rows)",
                 fontsize=10)
    ax.grid(axis="x", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_signals(df: pd.DataFrame, fs: int, window: int, path, subject: int = 1) -> None:
    """Ankle acceleration magnitude for a few activities, with one window length marked."""
    fig, axes = plt.subplots(len(SIGNAL_ACTIVITIES), 1, figsize=(7, 6), sharex=True, sharey=True)
    n = SIGNAL_SECONDS * fs
    for ax, act in zip(axes, SIGNAL_ACTIVITIES):
        seg = df[(df["subject"] == subject) & (df["label"] == act)].iloc[fs * 10: fs * 10 + n]
        mag = np.linalg.norm(seg[["ankle_acc_x", "ankle_acc_y", "ankle_acc_z"]].to_numpy(), axis=1)
        t = np.arange(len(mag)) / fs
        ax.axvspan(0, window / fs, color="#f0f0f0", lw=0)
        ax.plot(t, mag, color=BAR_COLOR, lw=1.2)
        ax.set_ylabel(ACTIVITIES[act], rotation=0, ha="right", va="center", fontsize=9)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0].text(window / fs / 2, axes[0].get_ylim()[1], f"one window = {window / fs:.2f} s",
                 ha="center", va="bottom", fontsize=8, color="#555555")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Ankle acceleration magnitude (m/s²), subject {subject}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run() -> None:
    config = load_config()
    fs = config["data"]["sampling_rate_hz"]
    out = resolve(config["output"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)

    raw = load_dataset(resolve(config["data"]["raw_dir"]), drop_null_class=False)
    summary = label_summary(raw, fs)
    summary.to_csv(out / "eda_summary.csv")
    print(summary.to_string())
    print(f"{len(raw)} rows in total, {int((raw['label'] != 0).sum())} labeled")

    plot_durations(summary, out / "fig_eda_durations.png")
    plot_signals(raw[raw["label"] != 0], fs, config["windowing"]["size"], out / "fig_eda_signals.png")
    print(f"Figures written to {out}")


if __name__ == "__main__":
    run()
