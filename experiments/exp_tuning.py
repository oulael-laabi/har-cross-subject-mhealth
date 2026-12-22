"""Experiment C (owner: Haidala LAAROUSSI) — hyperparameter tuning leakage and final protocol.

C1. Tuning on the test set. Outer loop = LOSO (10 unseen persons), four models.
    For every outer fold we fit every grid point on the training subjects and
    score it on the test subject, which gives a (fold x grid point) score table.
      nested         GridSearchCV + GroupKFold on the training subjects only
                     (src/train.py): the test subject never influences the choice.
      tuned on test  ONE grid point for all folds, the one with the best mean
                     LOSO test score (the classic mistake: report the best row
                     of a grid search run on the test results).
      oracle         the best grid point chosen separately for each test person
                     (upper bound of how much test-set tuning can inflate).
    optimism = leaky score - nested score.
C2. Personalized vs general-purpose recognition. For each subject the SAME test
    windows are used: the last 30 % of each of its activity segments (temporal
    split with a gap, see src/evaluate.py). Only the training data changes:
      personalized   first 70 % of this subject's own segments
      general        the 9 other subjects (LOSO, the person is never seen)
      general + own  the 9 other subjects + first 70 % of this subject
    Hyperparameters are fixed to the configuration most often chosen by the
    nested search in C1, so only the training population changes.

Run from the project root:  python -m experiments.exp_tuning
Re-draw figures only:       python -m experiments.exp_tuning --plot-only
Outputs (results/):
  exp_tuning.csv                     C1 summary per model and protocol
  exp_tuning_folds.csv               C1 score of every grid point on every fold
  exp_personalized_vs_general.csv    C2 F1 per subject, model and training data
  exp_personalized_summary.csv       C2 mean / std / min per model and training data
  fig_tuning.png, fig_personalized.png
"""
import argparse
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid

from main import build_features
from src.evaluate import get_splits, temporal_split
from src.model import build_model, param_grid
from src.train import tune_and_fit
from src.utils import load_config, resolve, set_seed

MODELS = ["knn", "logreg", "svm", "random_forest"]
MODEL_LABELS = {"knn": "kNN", "logreg": "Logistic reg.", "svm": "SVM",
                "random_forest": "Random forest"}
TUNING = ["nested", "tuned_on_test", "oracle"]
TUNING_LABELS = {"nested": "Nested CV (correct)", "tuned_on_test": "Tuned on test",
                 "oracle": "Best per test person"}
TRAINING = ["personalized", "general", "general_plus_own"]
TRAINING_LABELS = {"personalized": "Personalized (own data only)",
                   "general": "General (LOSO, person unseen)",
                   "general_plus_own": "General + own data"}
# Categorical slots of the colorblind-safe palette (blue / orange as in Exp A-B
# for the honest vs optimistic ends; aqua for the third protocol).
TUNING_COLORS = {"nested": "#f47230", "tuned_on_test": "#257de0", "oracle": "#00b894"}
TRAINING_COLORS = {"personalized": "#257de0", "general": "#f47230",
                   "general_plus_own": "#00b894"}
TEXT, GRID = "#333333", "#e5e5e5"


def fit_score(name, params, X, y, tr, te, seed):
    model = build_model(name, seed).set_params(**params)
    model.fit(X[tr], y[tr])
    return f1_score(y[te], model.predict(X[te]), average="macro")


# ---------------------------------------------------------------- C1
def run_tuning(data, X, config):
    folds, rows, chosen = [], [], {}
    splits = get_splits("loso", data, config)
    for name in MODELS:
        grid = list(ParameterGrid(param_grid(name, config)))
        table = np.zeros((len(splits), len(grid)))          # fold x grid point
        nested, nested_params = [], []
        for f, (tr, te) in enumerate(splits):
            subject = int(data.subject[te][0])
            for g, params in enumerate(grid):
                table[f, g] = fit_score(name, params, X, data.y, tr, te, config["seed"])
                folds.append({"model": name, "subject": subject, "params": params,
                              "f1_macro": table[f, g]})
            model, params = tune_and_fit(name, X[tr], data.y[tr], data.subject[tr], config)
            nested.append(f1_score(data.y[te], model.predict(X[te]), average="macro"))
            nested_params.append(params)
            print(f"{name:13s} S{subject:<2d} nested {nested[-1]:.3f}  "
                  f"best-on-test {table[f].max():.3f}", flush=True)

        best_g = int(table.mean(axis=0).argmax())
        scores = {"nested": np.array(nested),
                  "tuned_on_test": table[:, best_g],
                  "oracle": table.max(axis=1)}
        most_common = Counter(str(p) for p in nested_params).most_common(1)[0][0]
        chosen[name] = next(p for p in nested_params if str(p) == most_common)
        for protocol, s in scores.items():
            rows.append({"model": name, "protocol": protocol,
                         "f1_mean": s.mean(), "f1_std": s.std(), "f1_min": s.min(),
                         "optimism_vs_nested": s.mean() - scores["nested"].mean(),
                         "params": (grid[best_g] if protocol == "tuned_on_test"
                                    else "per fold")})
    return pd.DataFrame(rows), pd.DataFrame(folds), chosen


# ---------------------------------------------------------------- C2
def run_personalized(data, X, config, chosen):
    """Same test windows per subject; only the training population changes."""
    own_tr, own_te = temporal_split(data, config["evaluation"]["test_size"],
                                    config["windowing"]["size"])[0]
    in_own_tr = np.zeros(len(data.y), bool); in_own_tr[own_tr] = True
    in_own_te = np.zeros(len(data.y), bool); in_own_te[own_te] = True
    rows = []
    for name in MODELS:
        for s in np.unique(data.subject):
            me = data.subject == s
            te = np.where(me & in_own_te)[0]
            train_sets = {"personalized": np.where(me & in_own_tr)[0],
                          "general": np.where(~me)[0],
                          "general_plus_own": np.where(~me | (me & in_own_tr))[0]}
            for training, tr in train_sets.items():
                f1 = fit_score(name, chosen[name], X, data.y, tr, te, config["seed"])
                rows.append({"model": name, "subject": int(s), "training": training,
                             "n_train": len(tr), "n_test": len(te), "f1_macro": f1})
            print(f"{name:13s} S{int(s):<2d} " + "  ".join(
                f"{r['training']} {r['f1_macro']:.3f}" for r in rows[-3:]), flush=True)
    per_subject = pd.DataFrame(rows)
    summary = (per_subject.groupby(["model", "training"], sort=False)["f1_macro"]
               .agg(f1_mean="mean", f1_std=lambda v: v.std(ddof=0), f1_min="min")
               .reset_index())
    summary["params"] = summary["model"].map(lambda n: str(chosen[n]))
    return per_subject, summary


# ---------------------------------------------------------------- figures
def dot_plot(df, key, order, colors, labels, title, path):
    """One row per model, one dot per protocol (x = mean macro-F1 over subjects)."""
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for i, name in enumerate(MODELS):
        sub = df[df["model"] == name].set_index(key)["f1_mean"]
        ax.plot([sub.min(), sub.max()], [i, i], color="#c9c9c9", lw=2, zorder=1)
        for p in order:
            ax.scatter(sub[p], i, s=70, color=colors[p], edgecolor="white", linewidth=1.5,
                       zorder=2, label=labels[p] if i == 0 else None)
        ax.text(sub.max() + 0.003, i, f"range {sub.max() - sub.min():.3f}",
                va="center", fontsize=8, color="#555555")
    ax.set_yticks(range(len(MODELS)), [MODEL_LABELS[m] for m in MODELS])
    ax.invert_yaxis()
    ax.set_xlabel("Macro F1, mean over the 10 subjects")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.22))
    ax.set_title(title, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_all(tuning, summary, results_dir):
    dot_plot(tuning, "protocol", TUNING, TUNING_COLORS, TUNING_LABELS,
             "Tuning on the test person changes LOSO F1 by at most 1.4 points",
             results_dir / "fig_tuning.png")
    dot_plot(summary, "training", TRAINING, TRAINING_COLORS, TRAINING_LABELS,
             "Same test windows, different training data: personalized vs general",
             results_dir / "fig_personalized.png")


# ---------------------------------------------------------------- main
def run(plot_only: bool = False) -> None:
    config = load_config()
    set_seed(config["seed"])
    results_dir = resolve(config["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    if plot_only:
        plot_all(pd.read_csv(results_dir / "exp_tuning.csv"),
                 pd.read_csv(results_dir / "exp_personalized_summary.csv"), results_dir)
        return

    data, X, _ = build_features(config)
    print(f"{len(data.y)} windows, {X.shape[1]} features")

    tuning, folds, chosen = run_tuning(data, X, config)
    tuning.to_csv(results_dir / "exp_tuning.csv", index=False)
    folds.to_csv(results_dir / "exp_tuning_folds.csv", index=False)

    per_subject, summary = run_personalized(data, X, config, chosen)
    per_subject.to_csv(results_dir / "exp_personalized_vs_general.csv", index=False)
    summary.to_csv(results_dir / "exp_personalized_summary.csv", index=False)

    plot_all(tuning, summary, results_dir)
    print(tuning.drop(columns="params").round(4).to_string(index=False))
    print(summary.drop(columns="params").round(4).to_string(index=False))
    print("Fixed hyperparameters for C2:", chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    run(parser.parse_args().plot_only)
