"""Loading the raw MHEALTH log files.

Owner: Oula EL-LAABI.

Each ``mHealth_subjectN.log`` holds 24 tab-separated columns sampled at 50 Hz:
23 sensor channels followed by the activity label (0 = no activity).
"""
from pathlib import Path

import pandas as pd

CHANNELS = [
    "chest_acc_x", "chest_acc_y", "chest_acc_z",
    "ecg_lead1", "ecg_lead2",
    "ankle_acc_x", "ankle_acc_y", "ankle_acc_z",
    "ankle_gyro_x", "ankle_gyro_y", "ankle_gyro_z",
    "ankle_mag_x", "ankle_mag_y", "ankle_mag_z",
    "arm_acc_x", "arm_acc_y", "arm_acc_z",
    "arm_gyro_x", "arm_gyro_y", "arm_gyro_z",
    "arm_mag_x", "arm_mag_y", "arm_mag_z",
]

ACTIVITIES = {
    1: "standing", 2: "sitting", 3: "lying", 4: "walking",
    5: "climbing_stairs", 6: "waist_bends", 7: "arm_elevation",
    8: "crouching", 9: "cycling", 10: "jogging", 11: "running", 12: "jumping",
}


def load_subject(path: str | Path, subject_id: int) -> pd.DataFrame:
    """Read one subject's log into a DataFrame with named columns.

    Adds ``subject`` and ``t`` (sample index within the recording) so that
    temporal and subject-aware splits remain possible after windowing.
    """
    df = pd.read_csv(path, sep=r"\s+", header=None, names=CHANNELS + ["label"])
    df["subject"] = subject_id
    df["t"] = range(len(df))
    return df


def load_dataset(raw_dir: str | Path, drop_null_class: bool = True) -> pd.DataFrame:
    """Load all 10 subjects. Optionally drop label 0 (unlabeled transitions).

    Dropping rows is done *before* windowing but windows are later built per
    contiguous activity segment, so no window ever spans two activities.
    """
    raw_dir = Path(raw_dir)
    frames = []
    for subject_id in range(1, 11):
        frames.append(load_subject(raw_dir / f"mHealth_subject{subject_id}.log", subject_id))
    df = pd.concat(frames, ignore_index=True)
    if drop_null_class:
        df = df[df["label"] != 0].reset_index(drop=True)
    return df
