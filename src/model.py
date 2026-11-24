"""Model definitions: classical classifiers from the course, wrapped with scaling.

The StandardScaler sits inside the Pipeline, so cross-validation fits it on
training folds only (no normalization leakage).
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_model(name: str, seed: int = 42) -> Pipeline:
    """Return an untrained ``scaler -> classifier`` pipeline."""
    classifiers = {
        "knn": KNeighborsClassifier(),
        "logreg": LogisticRegression(max_iter=2000, random_state=seed),
        "svm": SVC(random_state=seed),
        "random_forest": RandomForestClassifier(random_state=seed, n_jobs=-1),
    }
    return Pipeline([("scaler", StandardScaler()), ("clf", classifiers[name])])


def param_grid(name: str, config: dict) -> dict:
    """Prefix the config search space with ``clf__`` for GridSearchCV."""
    return {f"clf__{k}": v for k, v in config["models"][name].items()}
