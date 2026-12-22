"""Experiment D (owner: whole team) — points raised at the supervision meeting.

D1. Data cleaning: missing / infinite values, duplicated rows, constant channels
    on the raw recordings, and the class balance of the windows we train on.
D2. Correlation between the 161 features (heatmap) and whether removing
    redundant features changes the LOSO score. The redundancy filter is fitted
    on the training subjects of each fold only, so it cannot leak.
D3. Feature importance: which statistics, channels and body locations the
    random forest relies on (impurity importance, fitted on all windows: this
    is descriptive, not an evaluation) and the logistic regression's
    standardized coefficients.
D4. LDA and QDA (Gaussian discriminant analysis, lecture 4) added to the four
    other course models, all evaluated with the same
    protocol (LOSO outside, GroupKFold tuning inside). For every model we also
    report ROC-AUC (macro, one-vs-rest) and the F1 on the training subjects:
    a large train-test gap is overfitting to the people seen in training.

Run from the project root:  python -m experiments.exp_extra
Re-draw figures only:       python -m experiments.exp_extra --plot-only
Model comparison only:      python -m experiments.exp_extra --d4-only
Outputs (results/):
  extra_data_quality.csv     D1 missing values, duplicates, constant channels
  extra_class_balance.csv    D1 windows per activity
  extra_correlation.csv      D2 LOSO score with and without redundant features
  extra_corr_pairs.csv       D2 most correlated feature pairs
  extra_importance.csv       D3 importance of every feature (RF + logistic reg.)
  extra_models.csv           D4 F1, AUC and train-test gap per model
  extra_models_folds.csv     D4 every LOSO fold
  fig_class_balance.png, fig_correlation.png, fig_importance.png, fig_models.png
"""
import argparse
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from main import build_features
from src.data import ACTIVITIES, CHANNELS, load_dataset
from src.evaluate import get_splits
from src.model import build_model
from src.train import tune_and_fit
from src.utils import load_config, resolve, set_seed

MODELS = ["knn", "logreg", "svm", "random_forest", "lda", "qda"]
MODEL_LABELS = {"knn": "kNN", "logreg": "Logistic reg.", "svm": "SVM",
                "random_forest": "Random forest", "lda": "LDA", "qda": "QDA",
                "qda_noreg": "QDA, no regularization"}
LOCATIONS = {"chest": "Chest (acc.)", "ecg": "Chest (ECG)", "ankle": "Left ankle",
             "arm": "Right lower arm"}
BLUE, ORANGE, TEXT, GRID = "#257de0", "#f47230", "#333333", "#e5e5e5"
FINAL_C = 1                       # final logistic regression (configs: final_model)


def style(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


# ---------------------------------------------------------------- D1
def run_quality(config, data):
    raw = load_dataset(resolve(config["data"]["raw_dir"]), drop_null_class=False)
    values = raw[CHANNELS]
    rows = [
        ("rows (raw, all 10 subjects)", len(raw)),
        ("missing values (NaN)", int(values.isna().sum().sum())),
        ("infinite values", int(np.isinf(values.to_numpy()).sum())),
        ("duplicated rows within a subject (signals + label)",
         int(raw.duplicated(subset=CHANNELS + ["label", "subject"]).sum())),
        ("constant channels", int((values.std() == 0).sum())),
        ("rows with label 0 (transitions, removed)", int((raw["label"] == 0).sum())),
        ("labeled rows kept", int((raw["label"] != 0).sum())),
        ("windows (2.56 s, 50 % overlap)", len(data.y)),
    ]
    quality = pd.DataFrame(rows, columns=["check", "value"])
    counts = pd.Series(data.y).value_counts().sort_index()
    balance = pd.DataFrame({"label": counts.index,
                            "activity": [ACTIVITIES[i] for i in counts.index],
                            "windows": counts.values,
                            "share_pct": 100 * counts.values / counts.sum()})
    return quality, balance


# ---------------------------------------------------------------- D2
def order_by_channel(names):
    """Feature columns are grouped by statistic; regroup them by channel."""
    return sorted(range(len(names)), key=lambda i: (CHANNELS.index(names[i].split("__")[0]), i))


def redundant(X, threshold):
    """Greedy filter: keep a feature unless |r| > threshold with one already kept."""
    corr = np.abs(np.corrcoef(X, rowvar=False))
    keep = []
    for j in range(X.shape[1]):
        if all(corr[j, k] <= threshold for k in keep):
            keep.append(j)
    return np.array(keep)


def run_correlation(data, X, names, config):
    corr = np.corrcoef(X, rowvar=False)
    iu = np.triu_indices_from(corr, k=1)
    pairs = pd.DataFrame({"feature_a": np.array(names)[iu[0]], "feature_b": np.array(names)[iu[1]],
                          "r": corr[iu]})
    pairs["abs_r"] = pairs["r"].abs()
    pairs = pairs.sort_values("abs_r", ascending=False)

    rows = []
    splits = get_splits("loso", data, config)
    for threshold in [None, 0.95, 0.90, 0.80]:
        f1s, kept = [], []
        for tr, te in splits:
            cols = np.arange(X.shape[1]) if threshold is None else redundant(X[tr], threshold)
            model = build_model("logreg", config["seed"]).set_params(clf__C=FINAL_C)
            model.fit(X[tr][:, cols], data.y[tr])
            f1s.append(f1_score(data.y[te], model.predict(X[te][:, cols]), average="macro"))
            kept.append(len(cols))
        rows.append({"filter": "none" if threshold is None else f"|r| > {threshold}",
                     "features_kept_mean": np.mean(kept), "f1_mean": np.mean(f1s),
                     "f1_std": np.std(f1s), "f1_min": np.min(f1s)})
        print(f"D2 {rows[-1]['filter']:10s} {np.mean(kept):6.1f} features  "
              f"LOSO F1 {np.mean(f1s):.3f}", flush=True)
    summary = pd.DataFrame(rows)
    summary.attrs["n_pairs"] = len(pairs)
    return corr, pairs, summary


# ---------------------------------------------------------------- D3
def run_importance(data, X, names, config):
    rf = build_model("random_forest", config["seed"]).set_params(clf__n_estimators=300)
    rf.fit(X, data.y)
    lr = build_model("logreg", config["seed"]).set_params(clf__C=FINAL_C)
    lr.fit(X, data.y)
    imp = pd.DataFrame({
        "feature": names,
        "channel": [n.split("__")[0] for n in names],
        "statistic": [n.split("__")[1] for n in names],
        "rf_importance": rf.named_steps["clf"].feature_importances_,
        # mean |coefficient| over the 12 classes (multinomial model), on standardized features
        "logreg_abs_coef": np.abs(lr.named_steps["clf"].coef_).mean(axis=0),
    })
    imp["location"] = imp["channel"].str.split("_").str[0]
    return imp.sort_values("rf_importance", ascending=False)


# ---------------------------------------------------------------- D4
def macro_auc(model, X, y):
    proba = np.nan_to_num(model.predict_proba(X), nan=0.0)
    proba = proba / np.clip(proba.sum(axis=1, keepdims=True), 1e-12, None)
    try:
        return roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=model.classes_)
    except ValueError:
        return np.nan


def run_models(data, X, config, out):
    rows = []
    splits = get_splits("loso", data, config)
    for name in MODELS + ["qda_noreg"]:
        for tr, te in splits:
            subject = int(data.subject[te][0])
            if name == "qda_noreg":     # what QDA does without its regularization
                params = {"clf__solver": "svd", "clf__shrinkage": None}
                model = build_model("qda", config["seed"]).set_params(**params)
                try:
                    model.fit(X[tr], data.y[tr])
                except np.linalg.LinAlgError as err:
                    rows.append({"model": name, "subject": subject, "params": params,
                                 "f1_test": np.nan, "f1_train": np.nan, "auc_test": np.nan,
                                 "error": str(err).split(".")[0]})
                    print(f"D4 {name:13s} S{subject:<2d} cannot be fitted: {rows[-1]['error']}")
                    continue
            else:
                model, params = tune_and_fit(name, X[tr], data.y[tr], data.subject[tr], config)
                if name == "svm":       # probabilities for the AUC (Platt scaling)
                    model.set_params(clf__probability=True).fit(X[tr], data.y[tr])
            rows.append({
                "model": name, "subject": subject, "params": params,
                "f1_test": f1_score(data.y[te], model.predict(X[te]), average="macro"),
                "f1_train": f1_score(data.y[tr], model.predict(X[tr]), average="macro"),
                "auc_test": macro_auc(model, X[te], data.y[te]),
            })
            r = rows[-1]
            print(f"D4 {name:13s} S{subject:<2d} F1 test {r['f1_test']:.3f} "
                  f"train {r['f1_train']:.3f} AUC {r['auc_test']:.4f}", flush=True)
        pd.DataFrame(rows).to_csv(out / "extra_models_folds.csv", index=False)   # checkpoint
    folds = pd.DataFrame(rows)
    summary = (folds.groupby("model", sort=False)
               .agg(f1_mean=("f1_test", "mean"), f1_std=("f1_test", lambda v: v.std(ddof=0)),
                    f1_min=("f1_test", "min"), f1_train_mean=("f1_train", "mean"),
                    auc_mean=("auc_test", "mean"), auc_std=("auc_test", lambda v: v.std(ddof=0)))
               .reset_index())
    summary["train_test_gap"] = summary["f1_train_mean"] - summary["f1_mean"]
    return summary, folds


# ---------------------------------------------------------------- figures
def plot_balance(balance, path):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    y = np.arange(len(balance))
    ax.barh(y, balance["windows"], color=BLUE, height=0.6)
    for i, (w, s) in enumerate(zip(balance["windows"], balance["share_pct"])):
        ax.text(w + 8, i, f"{w}  ({s:.1f} %)", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, balance["activity"])
    ax.invert_yaxis()
    ax.set_xlabel("Windows (all 10 subjects)")
    ax.set_xlim(0, balance["windows"].max() * 1.25)
    style(ax)
    ax.set_title("Balanced classes except jumping (20 s per subject instead of 1 min)",
                 fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_correlation(corr, names, summary, path):
    order = order_by_channel(names)
    c = corr[np.ix_(order, order)]
    n_stats = len(names) // len(CHANNELS)
    fig, ax = plt.subplots(figsize=(8.2, 7.4))
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    centers = np.arange(len(CHANNELS)) * n_stats + (n_stats - 1) / 2
    ax.set_xticks(centers, CHANNELS, rotation=90, fontsize=6.5)
    ax.set_yticks(centers, CHANNELS, fontsize=6.5)
    for b in np.arange(1, len(CHANNELS)) * n_stats - 0.5:
        ax.axhline(b, color="white", lw=0.4)
        ax.axvline(b, color="white", lw=0.4)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Pearson r", fontsize=8)
    iu = np.triu_indices_from(corr, k=1)
    high = int((np.abs(corr[iu]) > 0.9).sum())
    ax.set_title(f"161 features, grouped by channel (7 statistics each): "
                 f"{high} of {len(iu[0])} pairs have |r| > 0.9", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_importance(imp, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    top = imp.head(15)
    a1.barh(range(len(top)), top["rf_importance"], color=BLUE, height=0.6)
    a1.set_yticks(range(len(top)), top["feature"], fontsize=8)
    a1.invert_yaxis()
    a1.set_xlabel("Random forest importance (mean impurity decrease)")
    a1.set_title("Top 15 features", fontsize=10)
    style(a1)
    loc = imp.groupby("location")["rf_importance"].sum().sort_values(ascending=False)
    a2.barh(range(len(loc)), loc.values, color=BLUE, height=0.6)
    for i, v in enumerate(loc.values):
        a2.text(v + 0.005, i, f"{100 * v:.1f} %", va="center", fontsize=8, color=TEXT)
    a2.set_yticks(range(len(loc)), [LOCATIONS[k] for k in loc.index], fontsize=8.5)
    a2.invert_yaxis()
    a2.set_xlim(0, loc.max() * 1.25)
    a2.set_xlabel("Share of total importance")
    a2.set_title("By body location", fontsize=10)
    style(a2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_models(summary, path):
    s = summary.set_index("model").loc[MODELS + ["qda_noreg"]].dropna(subset=["f1_mean"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True,
                                 gridspec_kw={"width_ratios": [1.5, 1]})
    y = np.arange(len(s))
    for i, (tr, te) in enumerate(zip(s["f1_train_mean"], s["f1_mean"])):
        a1.plot([te, tr], [i, i], color="#c9c9c9", lw=2, zorder=1)
        a1.text(min(te, tr) - 0.01, i, f"gap {tr - te:.3f}", ha="right", va="center",
                fontsize=7.5, color="#555555")
    a1.scatter(s["f1_train_mean"], y, s=70, color=BLUE, edgecolor="white", linewidth=1.5,
               zorder=2, label="Training subjects")
    a1.scatter(s["f1_mean"], y, s=70, color=ORANGE, edgecolor="white", linewidth=1.5,
               zorder=2, label="Unseen subject (LOSO)")
    a1.set_yticks(y, [MODEL_LABELS[m] for m in s.index])
    a1.invert_yaxis()
    a1.set_xlim(max(0.0, s["f1_mean"].min() - 0.12), 1.005)
    a1.set_xlabel("Macro F1, mean over the 10 LOSO folds")
    a1.set_title("Overfitting = gap between seen and unseen people", fontsize=10)
    a1.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    style(a1)
    a2.barh(y, s["auc_mean"], color=ORANGE, height=0.55)
    for i, v in enumerate(s["auc_mean"]):
        a2.text(v - 0.002, i, f"{v:.3f}", ha="right", va="center", fontsize=8, color="white")
    lo = max(0.5, s["auc_mean"].min() - 0.03)
    a2.set_xlim(lo, 1.0)
    a2.set_xticks(np.round(np.arange(np.ceil(lo * 100) / 100, 1.0001, 0.01), 2))
    a2.set_xlabel("ROC-AUC (macro, one-vs-rest), unseen subject")
    a2.set_title("AUC on the LOSO test person", fontsize=10)
    style(a2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main
def run(plot_only: bool = False, d4_only: bool = False) -> None:
    config = load_config()
    set_seed(config["seed"])
    out = resolve(config["output"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    data, X, names = build_features(config)
    print(f"{len(data.y)} windows, {X.shape[1]} features")

    if d4_only:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            models, folds = run_models(data, X, config, out)
        models.to_csv(out / "extra_models.csv", index=False)
        folds.to_csv(out / "extra_models_folds.csv", index=False)
        print(models.round(4).to_string(index=False))
        plot_models(models, out / "fig_models.png")
        return
    if plot_only:
        balance = pd.read_csv(out / "extra_class_balance.csv")
        imp = pd.read_csv(out / "extra_importance.csv")
        models = pd.read_csv(out / "extra_models.csv")
        corr = np.corrcoef(X, rowvar=False)
    else:
        quality, balance = run_quality(config, data)
        quality.to_csv(out / "extra_data_quality.csv", index=False)
        balance.to_csv(out / "extra_class_balance.csv", index=False)
        print(quality.to_string(index=False))

        corr, pairs, corr_summary = run_correlation(data, X, names, config)
        pairs.head(30).to_csv(out / "extra_corr_pairs.csv", index=False)
        corr_summary.to_csv(out / "extra_correlation.csv", index=False)
        iu = np.abs(pairs["r"])
        print(f"pairs |r|>0.9: {(iu > 0.9).sum()} / {len(iu)}, |r|>0.95: {(iu > 0.95).sum()}")

        imp = run_importance(data, X, names, config)
        imp.to_csv(out / "extra_importance.csv", index=False)
        print(imp.head(10).round(4).to_string(index=False))

        with warnings.catch_warnings():      # QDA without regularization warns (collinearity)
            warnings.simplefilter("ignore")
            models, folds = run_models(data, X, config, out)
        models.to_csv(out / "extra_models.csv", index=False)
        folds.to_csv(out / "extra_models_folds.csv", index=False)
        print(models.round(4).to_string(index=False))

    plot_balance(balance, out / "fig_class_balance.png")
    plot_correlation(corr, names, None, out / "fig_correlation.png")
    plot_importance(imp, out / "fig_importance.png")
    plot_models(models, out / "fig_models.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--d4-only", action="store_true", help="rerun only the model comparison")
    args = parser.parse_args()
    run(args.plot_only, args.d4_only)
