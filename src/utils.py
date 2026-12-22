"""Small shared helpers: configuration, seeding, persistence.

Owner: whole team.
"""
from pathlib import Path
import pickle
import random

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = "configs/config.yaml") -> dict:
    """Load the YAML configuration (path relative to the project root)."""
    with open(PROJECT_ROOT / path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(path: str | Path) -> Path:
    """Turn a config path into an absolute path under the project root."""
    return PROJECT_ROOT / path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def save_pickle(obj, path: str | Path) -> None:
    path = resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: str | Path):
    with open(resolve(path), "rb") as f:
        return pickle.load(f)
