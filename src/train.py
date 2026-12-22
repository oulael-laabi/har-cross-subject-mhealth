"""Training logic: hyperparameter search on training data only, then fit.

Owner: Haidala LAAROUSSI.
"""
import numpy as np
from sklearn.model_selection import GridSearchCV, GroupKFold

from src.evaluate import compute_metrics
from src.model import build_model, param_grid


def tune_and_fit(name: str, X, y, groups, config: dict):
    """Grid search with GroupKFold over training subjects (inner loop of nested CV).

    Using subject groups in the inner loop keeps hyperparameter selection
    consistent with the goal: generalizing to people not seen in training.
    With LOSO outside (9 training subjects), 3 inner folds = 3 validation
    subjects per fold. The test fold is never passed here: Exp C1 measures how
    much the score would be inflated if it were.
    """
    search = GridSearchCV(
        build_model(name, config["seed"]),
        param_grid(name, config),
        cv=GroupKFold(n_splits=config["tuning"]["inner_cv_folds"]),
        scoring=config["tuning"]["scoring"],
        n_jobs=-1,
    )
    search.fit(X, y, groups=groups)
    return search.best_estimator_, search.best_params_


def cross_validate(name: str, X, y, groups, splits, config: dict) -> list[dict]:
    """Outer loop: for each split, tune on train only and score on test."""
    results = []
    for fold, (tr, te) in enumerate(splits):
        model, params = tune_and_fit(name, X[tr], y[tr], groups[tr], config)
        metrics = compute_metrics(y[te], model.predict(X[te]))
        results.append({"fold": fold, **metrics, "params": params})
    return results


def summarize(results: list[dict]) -> dict:
    f1 = np.array([r["f1_macro"] for r in results])
    acc = np.array([r["accuracy"] for r in results])
    return {"f1_mean": float(f1.mean()), "f1_std": float(f1.std()),
            "acc_mean": float(acc.mean()), "acc_std": float(acc.std())}
