"""Training entry point: load -> window -> features -> evaluate -> train final model -> save.

Owner: Haidala LAAROUSSI.

Usage:
    python main.py                      # uses configs/config.yaml
    python main.py --skip-cv            # only train and save the final model
"""
import argparse
import json

import numpy as np

from src.data import load_dataset
from src.evaluate import compute_metrics, get_splits
from src.preprocessing import extract_features, make_windows
from src.train import cross_validate, summarize, tune_and_fit
from src.utils import load_config, resolve, save_pickle, set_seed


def build_features(config: dict):
    """Run the shared preprocessing pipeline and return features + window metadata."""
    df = load_dataset(resolve(config["data"]["raw_dir"]), config["data"]["drop_null_class"])
    w = config["windowing"]
    data = make_windows(df, w["size"], w["step"], config["data"]["channels"])
    X, names = extract_features(data.X, config["features"]["statistics"], data.channels)
    return data, X, names


def main(config_path: str, skip_cv: bool) -> None:
    config = load_config(config_path)
    set_seed(config["seed"])
    name = config["final_model"]

    data, X, feature_names = build_features(config)
    print(f"{len(data.y)} windows, {X.shape[1]} features, {len(np.unique(data.subject))} subjects")

    if not skip_cv:
        strategy = config["evaluation"]["strategy"]
        results = cross_validate(name, X, data.y, data.subject,
                                 get_splits(strategy, data, config), config)
        summary = summarize(results)
        print(f"[{strategy}] {name}: F1-macro {summary['f1_mean']:.3f} ± {summary['f1_std']:.3f}")
        out = resolve(config["output"]["results_dir"]) / f"cv_{strategy}_{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": summary, "folds": results}, indent=2, default=str))

    # Final model: trained on every subject except the held-out ones,
    # which test.py uses as genuinely unseen people.
    holdout = config["evaluation"]["holdout_subjects"]
    train = ~np.isin(data.subject, holdout)
    model, params = tune_and_fit(name, X[train], data.y[train], data.subject[train], config)
    metrics = compute_metrics(data.y[~train], model.predict(X[~train]))
    print(f"Final {name} {params} on held-out subjects {holdout}: "
          f"F1-macro {metrics['f1_macro']:.3f}, accuracy {metrics['accuracy']:.3f}")

    save_pickle({"model": model, "config": config, "feature_names": feature_names},
                config["output"]["model_path"])
    print(f"Saved to {config['output']['model_path']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--skip-cv", action="store_true")
    args = parser.parse_args()
    main(args.config, args.skip_cv)
