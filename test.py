"""Inference on new, unseen samples with the saved model (independent of training).

Owner: Haidala LAAROUSSI.

Usage:
    python test.py                                  # first held-out subject from the config
    python test.py --log path/to/mHealth_subjectN.log
"""
import argparse
from collections import Counter

from src.data import ACTIVITIES, load_subject
from src.evaluate import compute_metrics
from src.preprocessing import extract_features, make_windows
from src.utils import load_pickle, resolve


def main(model_path: str, log_path: str | None) -> None:
    bundle = load_pickle(model_path)
    model, config = bundle["model"], bundle["config"]

    if log_path is None:
        subject = config["evaluation"]["holdout_subjects"][0]
        log_path = resolve(config["data"]["raw_dir"]) / f"mHealth_subject{subject}.log"
    df = load_subject(log_path, subject_id=0)
    df = df[df["label"] != 0]

    # Non-overlapping windows: each prediction covers a distinct 2.56 s of signal.
    size = config["windowing"]["size"]
    data = make_windows(df, size, size, config["data"]["channels"])
    X, _ = extract_features(data.X, config["features"]["statistics"], data.channels)
    pred = model.predict(X)

    print(f"{log_path}: {len(pred)} windows of {size / config['data']['sampling_rate_hz']:.2f} s")
    for i in range(0, len(pred), max(1, len(pred) // 10)):
        print(f"  window {i:4d}: true={ACTIVITIES[data.y[i]]:<16} predicted={ACTIVITIES[pred[i]]}")
    m = compute_metrics(data.y, pred)
    print(f"F1-macro {m['f1_macro']:.3f}, accuracy {m['accuracy']:.3f}")
    print("Most frequent predictions:", Counter(ACTIVITIES[p] for p in pred).most_common(3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/best_model.pkl")
    parser.add_argument("--log", default=None, help="raw MHEALTH .log file to classify")
    args = parser.parse_args()
    main(args.model, args.log)
