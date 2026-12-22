"""Experiment B (owner: Dina EL KETTANI) — how the splitting strategy changes the estimate.

Same windows, same 161 features, same models, same tuning protocol
(GridSearchCV with GroupKFold over the *training* subjects, see src/train.py).
Only the train/test split changes, so any difference in score comes from the split.

B1. Five strategies x four models:
      random          window-level random split (70/30)
      stratified      same, preserving class proportions
      temporal        inside each activity segment: beginning -> train, end -> test
      subject_holdout train on subjects 1-8, test on subjects 9 and 10
      loso            Leave-One-Subject-Out, 10 folds (one unseen person per fold)
B2. random and stratified are repeated with 5 seeds, so their std is a std over
    seeds; for loso the std is over the 10 test subjects; temporal and
    subject_holdout are a single deterministic split (no std).
B3. LOSO per subject: which person is hardest, and which activities are confused
    (confusion matrix pooled over the 10 LOSO folds, best model).
B4. Hold-out of pairs of subjects (1,2) ... (9,10): the default pair (9,10)
    scores ~1.000 while other pairs score clearly lower, so a single hold-out
    split can tell a very optimistic story depending on who is held out.

Run from the project root:   python -m experiments.exp_splits
Re-draw figures only:        python -m experiments.exp_splits --plot-only
Outputs (results/):
  exp_splits.csv           B1+B2  strategy x model summary
  exp_splits_folds.csv     every single evaluation (seed / subject / split)
  exp_loso_subjects.csv    B3     F1 per LOSO test subject and model
  exp_loso_confusions.csv  B3     most frequent confusions (all subjects + hardest subject)
  exp_holdout_pairs.csv    B4     F1 when holding out each pair of subjects
  fig_splits.png           F1 per strategy, bars grouped by model
  fig_loso_subjects.png    F1 per LOSO subject
  fig_confusion_loso.png   row-normalized confusion matrix (best model, LOSO)
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, f1_score

from main import build_features
from src.data import ACTIVITIES
from src.evaluate import (compute_metrics, get_splits, random_split,
                          stratified_split, subject_holdout_split)
from src.train import tune_and_fit
from src.utils import load_config, resolve, set_seed

MODELS = ["knn", "logreg", "svm", "random_forest"]
# Ordered from the most optimistic (window-level) to the most honest (unseen person).
STRATEGIES = ["random", "stratified", "temporal", "subject_holdout", "loso"]
N_SEEDS = 5
HOLDOUT_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]

# Categorical slots 1-5 of the colorblind-safe palette; random and loso keep the
# same colors as in Experiment A (blue / orange) so the figures read together.
COLORS = {"random": "#257de0", "stratified": "#00b894", "temporal": "#f2a600",
          "subject_holdout": "#ee7fac", "loso": "#f47230"}
LABELS = {"random": "Random (5 seeds)", "stratified": "Stratified (5 seeds)",
          "temporal": "Temporal", "subject_holdout": "Hold-out subjects 9-10",
          "loso": "LOSO (10 subjects)"}
MODEL_LABELS = {"knn": "kNN", "logreg": "Logistic reg.", "svm": "SVM",
                "random_forest": "Random forest"}
TEXT, MUTED, GRID = "#333333", "#666666", "#e5e5e5"


# ---------------------------------------------------------------- evaluation
def evaluate_split(name, X, data, tr, te, config):
    """Tune on the training part only (inner GroupKFold), then predict the test part."""
    model, params = tune_and_fit(name, X[tr], data.y[tr], data.subject[tr], config)
    return model.predict(X[te]), params


def labelled_splits(strategy, data, config):
    """Yield ``(run_label, train_idx, test_idx)`` for one strategy.

    random / stratified: one split per seed (B2). loso: one split per subject.
    """
    ev = config["evaluation"]
    if strategy in ("random", "stratified"):
        splitter = random_split if strategy == "random" else stratified_split
        for k in range(N_SEEDS):
            seed = config["seed"] + k
            (tr, te), = splitter(data, ev["test_size"], seed)
            yield f"seed {seed}", tr, te
    elif strategy == "loso":
        for tr, te in get_splits("loso", data, config):
            yield f"subject {int(data.subject[te][0])}", tr, te
    else:
        (tr, te), = get_splits(strategy, data, config)
        yield "single split", tr, te


def run_strategies(data, X, config):
    """B1 + B2: every strategy x model; LOSO predictions are kept for B3."""
    folds, loso_preds = [], {}
    for name in MODELS:
        loso_preds[name] = np.empty_like(data.y)
        for strategy in STRATEGIES:
            for run, tr, te in labelled_splits(strategy, data, config):
                y_pred, params = evaluate_split(name, X, data, tr, te, config)
                m = compute_metrics(data.y[te], y_pred)
                folds.append({"model": name, "strategy": strategy, "run": run,
                              "n_train": len(tr), "n_test": len(te),
                              "f1_macro": m["f1_macro"], "accuracy": m["accuracy"],
                              "params": params})
                if strategy == "loso":
                    loso_preds[name][te] = y_pred
                print(f"{name:13s} {strategy:15s} {run:12s} F1 {m['f1_macro']:.3f}", flush=True)
    return pd.DataFrame(folds), loso_preds


def summarize_strategies(folds: pd.DataFrame) -> pd.DataFrame:
    """One row per (strategy, model); gap_vs_random = how much the split inflates F1."""
    std_over = {"random": "seeds", "stratified": "seeds", "loso": "subjects",
                "temporal": "-", "subject_holdout": "-"}
    rows = []
    for (name, strategy), g in folds.groupby(["model", "strategy"], sort=False):
        worst = g.loc[g["f1_macro"].idxmin()]
        rows.append({"strategy": strategy, "model": name, "n_evals": len(g),
                     "std_over": std_over[strategy],
                     "f1_mean": g["f1_macro"].mean(),
                     "f1_std": g["f1_macro"].std(ddof=0) if len(g) > 1 else np.nan,
                     "f1_min": g["f1_macro"].min(),
                     "acc_mean": g["accuracy"].mean(),
                     "worst_run": worst["run"] if strategy == "loso" else ""})
    out = pd.DataFrame(rows)
    ref = out[out["strategy"] == "random"].set_index("model")["f1_mean"]
    out["gap_vs_random"] = out["model"].map(ref) - out["f1_mean"]
    return out


def top_confusions(y_true, y_pred, scope, k=8):
    """Most frequent (true -> predicted) errors, with their share of the true class."""
    labels = sorted(ACTIVITIES)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    rows = []
    for i, t in enumerate(labels):
        support = cm[i].sum()
        for j, p in enumerate(labels):
            if i != j and cm[i, j] > 0:
                rows.append({"scope": scope, "true": ACTIVITIES[t], "predicted": ACTIVITIES[p],
                             "count": int(cm[i, j]), "share_of_true": cm[i, j] / support})
    return sorted(rows, key=lambda r: -r["count"])[:k]


def run_loso_analysis(data, folds, loso_preds, results_dir):
    """B3: per-subject F1, hardest subject, confused activities."""
    loso = folds[folds["strategy"] == "loso"].copy()
    loso["subject"] = loso["run"].str.replace("subject ", "").astype(int)
    per_subject = (loso.pivot(index="subject", columns="model", values="f1_macro")
                   [MODELS].reset_index())
    per_subject["mean_over_models"] = per_subject[MODELS].mean(axis=1)
    per_subject.to_csv(results_dir / "exp_loso_subjects.csv", index=False)

    best = max(MODELS, key=lambda n: loso.loc[loso["model"] == n, "f1_macro"].mean())
    worst_subject = int(per_subject.loc[per_subject["mean_over_models"].idxmin(), "subject"])
    y_pred = loso_preds[best]
    w = data.subject == worst_subject
    conf = (top_confusions(data.y, y_pred, f"all subjects ({best})")
            + top_confusions(data.y[w], y_pred[w], f"subject {worst_subject} ({best})"))
    pd.DataFrame(conf).to_csv(results_dir / "exp_loso_confusions.csv", index=False)
    return per_subject, best, worst_subject


def run_holdout_pairs(data, X, config):
    """B4: the hold-out score depends heavily on which two people are held out."""
    rows = []
    for name in MODELS:
        for pair in HOLDOUT_PAIRS:
            (tr, te), = subject_holdout_split(data, list(pair))
            y_pred, _ = evaluate_split(name, X, data, tr, te, config)
            f1 = f1_score(data.y[te], y_pred, average="macro")
            rows.append({"model": name, "holdout_subjects": f"{pair[0]},{pair[1]}",
                         "f1_macro": f1,
                         "note": "default hold-out in config.yaml" if pair == (9, 10) else ""})
            print(f"{name:13s} holdout {pair} F1 {f1:.3f}", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def _clean(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def plot_splits(summary: pd.DataFrame, path) -> None:
    """Grouped bars: one group per model, one bar per strategy, whisker = std."""
    fig, ax = plt.subplots(figsize=(9, 4.4))
    width = 0.16
    for k, strategy in enumerate(STRATEGIES):
        s = summary[summary["strategy"] == strategy].set_index("model").loc[MODELS]
        x = np.arange(len(MODELS)) + (k - 2) * width
        ax.bar(x, s["f1_mean"], width * 0.88, color=COLORS[strategy], label=LABELS[strategy],
               yerr=s["f1_std"].fillna(0),
               error_kw={"elinewidth": 1, "ecolor": TEXT, "capsize": 0})
        if strategy in ("random", "loso"):   # label only the two ends of the story
            for xi, v in zip(x, s["f1_mean"]):
                ax.text(xi, 0.03, f"{v:.3f}", ha="center", va="bottom", rotation=90,
                        fontsize=8, color="white")
    ax.set_xticks(np.arange(len(MODELS)), [MODEL_LABELS[m] for m in MODELS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro F1 (test)")
    _clean(ax)
    ax.legend(frameon=False, fontsize=8.5, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.08))
    ax.set_title("Same features, same models: only the split changes\n"
                 "whisker = std over seeds (random, stratified) or over subjects (LOSO)",
                 fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_loso_subjects(per_subject: pd.DataFrame, path) -> None:
    """Dot plot: F1 of each LOSO test subject, one marker per model."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    model_colors = dict(zip(MODELS, ["#257de0", "#f47230", "#00b894", "#6a4ce2"]))
    markers = dict(zip(MODELS, ["o", "s", "^", "D"]))
    x = np.arange(len(per_subject))
    for k, name in enumerate(MODELS):   # small horizontal offset so ties stay visible
        ax.scatter(x + (k - 1.5) * 0.12, per_subject[name], s=45, color=model_colors[name], marker=markers[name],
                   edgecolor="white", linewidth=1, label=MODEL_LABELS[name], zorder=3)
    worst = per_subject["mean_over_models"].idxmin()
    ax.annotate(f"hardest: S{int(per_subject.loc[worst, 'subject'])}",
                (worst, per_subject.loc[worst, MODELS].min()), xytext=(0, -18),
                textcoords="offset points", ha="center", fontsize=8.5, color=TEXT)
    lo = per_subject[MODELS].min().min()
    ax.set_ylim(max(0, lo - 0.08), 1.01)
    ax.set_xticks(x, [f"S{int(s)}" for s in per_subject["subject"]])
    ax.set_xlabel("LOSO test subject (never seen in training)")
    ax.set_ylabel("Macro F1")
    _clean(ax)
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.2))
    ax.set_title("LOSO: the score depends on who the new person is", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusion(data, y_pred, best, path) -> None:
    """Row-normalized confusion matrix (recall per activity), LOSO predictions pooled."""
    labels = sorted(ACTIVITIES)
    cm = confusion_matrix(data.y, y_pred, labels=labels, normalize="true")
    cmap = LinearSegmentedColormap.from_list(
        "blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=1)
    names = [ACTIVITIES[l].replace("_", " ") for l in labels]
    ax.set_xticks(range(len(labels)), names, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(labels)), names, fontsize=8.5)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] >= 0.01:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else TEXT)
    ax.set_xlabel("Predicted activity")
    ax.set_ylabel("True activity")
    ax.set_title(f"LOSO confusion matrix, {MODEL_LABELS[best]} (row = share of true class)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main
def run(plot_only: bool = False) -> None:
    config = load_config()
    set_seed(config["seed"])
    results_dir = resolve(config["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    if plot_only:
        plot_splits(pd.read_csv(results_dir / "exp_splits.csv"),
                    results_dir / "fig_splits.png")
        plot_loso_subjects(pd.read_csv(results_dir / "exp_loso_subjects.csv"),
                           results_dir / "fig_loso_subjects.png")
        return

    data, X, _ = build_features(config)
    print(f"{len(data.y)} windows, {X.shape[1]} features")

    folds, loso_preds = run_strategies(data, X, config)
    folds.to_csv(results_dir / "exp_splits_folds.csv", index=False)
    summary = summarize_strategies(folds)
    summary.to_csv(results_dir / "exp_splits.csv", index=False)

    per_subject, best, worst = run_loso_analysis(data, folds, loso_preds, results_dir)
    pairs = run_holdout_pairs(data, X, config)
    pairs.to_csv(results_dir / "exp_holdout_pairs.csv", index=False)

    plot_splits(summary, results_dir / "fig_splits.png")
    plot_loso_subjects(per_subject, results_dir / "fig_loso_subjects.png")
    plot_confusion(data, loso_preds[best], best, results_dir / "fig_confusion_loso.png")

    print(summary[["strategy", "model", "f1_mean", "f1_std", "f1_min", "gap_vs_random"]]
          .round(3).to_string(index=False))
    print(f"Best LOSO model: {best}; hardest subject: {worst}")
    print(pairs.pivot(index="holdout_subjects", columns="model", values="f1_macro").round(3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    run(parser.parse_args().plot_only)
