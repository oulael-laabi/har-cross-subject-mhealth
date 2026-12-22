"""Validation curves (complement to Experiments C and D) — effect of one hyperparameter.

For each value of ONE hyperparameter (other settings as in configs/config.yaml),
every LOSO fold is fitted on the nine training subjects and scored twice:
  f1_train  macro F1 on the training subjects (the data the model has seen)
  f1_test   macro F1 on the unseen subject (LOSO)
  logistic regression  C           in 1e-4 ... 1e4   (final model: C = 1)
  kNN                  n_neighbors in 1 ... 201      (most frequent choice: k = 3)
A low train score means underfitting; a train score near 1 with a lower test
score means the model fits the known people better than a new person.
The hyperparameter is fixed here (no nested search), so C = 1 gives 0.954
instead of the nested 0.955 reported by main.py.

Run from the project root:  python -m experiments.exp_validation_curve   (about 1 min)
Re-draw the figure only:    python -m experiments.exp_validation_curve --plot-only
Outputs (results/):
  exp_validation_curve_folds.csv   F1 train / test for every value and LOSO fold
  exp_validation_curve.csv         mean over the 10 folds
  fig_validation_curve.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import LeaveOneGroupOut

from main import build_features
from src.model import build_model
from src.utils import load_config, resolve, set_seed

GRIDS = {"logreg": ("clf__C", [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000]),
         "knn": ("clf__n_neighbors", [1, 3, 5, 9, 15, 25, 51, 101, 201])}
CHOSEN = {"logreg": 1, "knn": 3}
LABEL = {"logreg": "Logistic regression: C", "knn": "kNN: k (n_neighbors)"}


def run_curves(config):
    data, X, _ = build_features(config)
    y, g = data.y, data.subject
    rows = []
    for name, (param, values) in GRIDS.items():
        base = build_model(name, config["seed"])
        for v in values:
            for tr, te in LeaveOneGroupOut().split(X, y, g):
                m = clone(base).set_params(**{param: v})
                if name == "logreg":
                    m.set_params(clf__max_iter=5000)
                m.fit(X[tr], y[tr])
                rows.append({"model": name, "param": param.split("__")[1], "value": v,
                             "subject": int(g[te][0]),
                             "f1_train": f1_score(y[tr], m.predict(X[tr]), average="macro"),
                             "f1_test": f1_score(y[te], m.predict(X[te]), average="macro")})
            print(f"{name} {param}={v}", flush=True)
    folds = pd.DataFrame(rows)
    summary = (folds.groupby(["model", "param", "value"], sort=False)[["f1_train", "f1_test"]]
               .mean().reset_index())
    summary["gap"] = summary["f1_train"] - summary["f1_test"]
    return folds, summary


def plot(summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, name in zip(axes, GRIDS):
        s = summary[summary["model"] == name]
        ax.plot(s["value"], s["f1_train"], "o-", color="#9c8400", label="training subjects")
        ax.plot(s["value"], s["f1_test"], "o-", color="#007a55", label="unseen subject (LOSO)")
        ax.axvline(CHOSEN[name], color="#e0699d", ls=":", lw=1.2)
        best = s.loc[s["f1_test"].idxmax()]
        ax.annotate(f"{best['f1_test']:.3f}", (best["value"], best["f1_test"]),
                    textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel(LABEL[name] + " (log scale)")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Macro F1 (mean over 10 LOSO folds)")
    axes[1].legend(loc="lower left", fontsize=8)
    fig.suptitle("Validation curves: underfitting at small C / large k, "
                 "person shift at every value", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run(plot_only: bool = False) -> None:
    config = load_config()
    set_seed(config["seed"])
    out = resolve(config["output"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if plot_only:
        summary = pd.read_csv(out / "exp_validation_curve.csv")
    else:
        folds, summary = run_curves(config)
        folds.to_csv(out / "exp_validation_curve_folds.csv", index=False)
        summary.to_csv(out / "exp_validation_curve.csv", index=False)
    print(summary.round(4).to_string(index=False))
    plot(summary, out / "fig_validation_curve.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    run(parser.parse_args().plot_only)
