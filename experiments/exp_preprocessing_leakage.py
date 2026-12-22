"""Experiment A (owner: Oula EL-LAABI) — leakage coming from preprocessing choices.

A1. Window overlap: step = size (0 %), size/2 (50 %), size/4 (75 %).
    For each overlap level, compare a random window-level split with LOSO.
    Expectation: the random-split score rises with overlap (neighbouring windows
    share samples and end up on both sides of the split), LOSO barely moves.
A2. Normalization: StandardScaler fitted on ALL windows before splitting
    (leaky: test statistics enter training) vs fitted inside the Pipeline on
    training folds only (correct, see src/model.py).
A3. Sensor subsets: all 23 channels vs a single body location (chest, ankle,
    arm). With fewer sensors the task is harder, so the gap between the random
    split and LOSO is no longer hidden by a ceiling near 1.0.

Hyperparameters are kept at fixed defaults on purpose: this experiment isolates
the effect of preprocessing; tuning is studied in Experiment C.

Run from the project root:  python -m experiments.exp_preprocessing_leakage
Outputs: results/exp_overlap.csv, results/exp_normalization.csv,
         results/exp_sensors.csv, results/fig_overlap.png, results/fig_sensors.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data import CHANNELS, load_dataset
from src.evaluate import compute_metrics, get_splits
from src.model import build_model
from src.preprocessing import extract_features, make_windows
from src.utils import load_config, resolve, set_seed

MODELS = ["knn", "random_forest"]
STRATEGIES = ["random", "loso"]
# Categorical slots 1-2 of a colorblind-safe palette.
COLORS = {"random": "#2a78d6", "loso": "#eb6834"}
LABELS = {"random": "Random split", "loso": "LOSO (unseen person)"}
SENSOR_SUBSETS = {
    "all sensors": CHANNELS,
    "chest acc": [c for c in CHANNELS if c.startswith("chest_acc")],
    "ankle (acc+gyro+mag)": [c for c in CHANNELS if c.startswith("ankle")],
    "arm (acc+gyro+mag)": [c for c in CHANNELS if c.startswith("arm")],
}


def evaluate(name, X, data, strategy, config, global_scaling=False) -> dict:
    """Fit one fixed-hyperparameter model per split and summarize test macro-F1.

    With ``global_scaling`` the scaler is fitted once on every window (train and
    test together) and removed from the pipeline: this reproduces the leak.
    """
    if global_scaling:
        X = StandardScaler().fit_transform(X)
    scores = []
    for tr, te in get_splits(strategy, data, config):
        model = build_model(name, config["seed"])
        if global_scaling:
            model.set_params(scaler="passthrough")
        model.fit(X[tr], data.y[tr])
        scores.append(compute_metrics(data.y[te], model.predict(X[te]))["f1_macro"])
    scores = np.array(scores)
    return {"f1_mean": scores.mean(), "f1_std": scores.std(), "f1_min": scores.min()}


def featurize(df, size, step, config, channels=None):
    """Windows + feature matrix for one (size, step) setting and channel set."""
    data = make_windows(df, size, step, channels or config["data"]["channels"])
    X, _ = extract_features(data.X, config["features"]["statistics"], data.channels)
    return data, X


def run_overlap(df, config) -> pd.DataFrame:
    """A1: same pipeline, only the window step changes."""
    size = config["windowing"]["size"]
    rows = []
    for step in [size, size // 2, size // 4]:
        data, X = featurize(df, size, step, config)
        overlap = round(100 * (1 - step / size))
        for name in MODELS:
            for strategy in STRATEGIES:
                r = evaluate(name, X, data, strategy, config)
                rows.append({"overlap_pct": overlap, "step": step, "n_windows": len(data.y),
                             "model": name, "strategy": strategy, **r})
                print(f"overlap {overlap:>2}% ({len(data.y):>5} windows) {name:<13} "
                      f"{strategy:<6} F1 {r['f1_mean']:.3f}", flush=True)
    return pd.DataFrame(rows)


def run_normalization(df, config) -> pd.DataFrame:
    """A2: scaler fitted on training folds only vs on all data."""
    w = config["windowing"]
    data, X = featurize(df, w["size"], w["step"], config)
    rows = []
    for name in MODELS:
        for strategy in STRATEGIES:
            for global_scaling in [False, True]:
                r = evaluate(name, X, data, strategy, config, global_scaling)
                scaling = "global (leaky)" if global_scaling else "per fold"
                rows.append({"model": name, "strategy": strategy, "scaling": scaling, **r})
                print(f"{name:<13} {strategy:<6} {scaling:<15} F1 {r['f1_mean']:.4f}", flush=True)
    return pd.DataFrame(rows)


def run_sensor_subsets(df, config) -> pd.DataFrame:
    """A3: same pipeline and models, only the set of sensor channels changes."""
    w = config["windowing"]
    rows = []
    for subset, channels in SENSOR_SUBSETS.items():
        data, X = featurize(df, w["size"], w["step"], config, channels)
        for name in MODELS:
            for strategy in STRATEGIES:
                r = evaluate(name, X, data, strategy, config)
                rows.append({"sensors": subset, "n_channels": len(channels),
                             "model": name, "strategy": strategy, **r})
                print(f"{subset:<21} {name:<13} {strategy:<6} F1 {r['f1_mean']:.3f}", flush=True)
    return pd.DataFrame(rows)


def plot_sensors(results: pd.DataFrame, path) -> None:
    """Dumbbell chart: random-split vs LOSO score per sensor subset, one panel per model."""
    subsets = list(SENSOR_SUBSETS)
    fig, axes = plt.subplots(1, len(MODELS), figsize=(9, 3.4), sharex=True, sharey=True)
    for ax, name in zip(axes, MODELS):
        sub = results[results["model"] == name].set_index(["sensors", "strategy"])["f1_mean"]
        for y, subset in enumerate(subsets):
            lo, hi = sub[(subset, "loso")], sub[(subset, "random")]
            ax.plot([lo, hi], [y, y], color="#c9c9c9", lw=2, zorder=1)
            for strategy, v in [("random", hi), ("loso", lo)]:
                ax.scatter(v, y, s=60, color=COLORS[strategy], zorder=2,
                           edgecolor="white", linewidth=1.5, label=LABELS[strategy] if y == 0 else None)
            ax.text((lo + hi) / 2, y + 0.22, f"gap {hi - lo:.2f}", ha="center", fontsize=8, color="#555555")
        ax.set_yticks(range(len(subsets)), subsets)
        ax.set_ylim(-0.6, len(subsets) - 0.4)
        ax.invert_yaxis()
        ax.set_title(name.replace("_", " "), fontsize=11)
        ax.set_xlabel("Macro F1")
        ax.grid(axis="x", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=2, loc="lower center")
    fig.suptitle("Fewer sensors: the random split hides a much larger cross-subject drop", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_overlap(results: pd.DataFrame, path) -> None:
    """One panel per model: macro-F1 vs overlap, one line per split strategy."""
    fig, axes = plt.subplots(1, len(MODELS), figsize=(9, 3.6), sharey=True)
    for ax, name in zip(axes, MODELS):
        sub = results[results["model"] == name]
        for strategy in STRATEGIES:
            s = sub[sub["strategy"] == strategy].sort_values("overlap_pct")
            ax.plot(s["overlap_pct"], s["f1_mean"], color=COLORS[strategy], lw=2,
                    marker="o", ms=7, label=LABELS[strategy])
            last = s.iloc[-1]
            ax.annotate(f"{last['f1_mean']:.3f}", (last["overlap_pct"], last["f1_mean"]),
                        xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=9, color="#333333")
        ax.set_title(name.replace("_", " "), fontsize=11)
        ax.set_xlabel("Window overlap (%)")
        ax.set_xticks(sorted(sub["overlap_pct"].unique()))
        ax.set_xlim(-5, 88)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Macro F1")
    axes[0].legend(frameon=False, fontsize=9, loc="center left")
    fig.suptitle("Window overlap vs measured score: random split vs unseen person", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run() -> None:
    config = load_config()
    set_seed(config["seed"])
    out = resolve(config["output"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df = load_dataset(resolve(config["data"]["raw_dir"]), config["data"]["drop_null_class"])

    print("== A1: window overlap ==")
    overlap = run_overlap(df, config)
    overlap.to_csv(out / "exp_overlap.csv", index=False)
    plot_overlap(overlap, out / "fig_overlap.png")

    print("== A2: normalization ==")
    run_normalization(df, config).to_csv(out / "exp_normalization.csv", index=False)

    print("== A3: sensor subsets ==")
    sensors = run_sensor_subsets(df, config)
    sensors.to_csv(out / "exp_sensors.csv", index=False)
    plot_sensors(sensors, out / "fig_sensors.png")
    print(f"Results written to {out}")


if __name__ == "__main__":
    run()
