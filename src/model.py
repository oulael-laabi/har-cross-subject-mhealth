"""Model definitions: classical classifiers from the course, wrapped with scaling.

Owner: Haidala LAAROUSSI.

The StandardScaler sits inside the Pipeline, so cross-validation fits it on
training folds only (no normalization leakage).

All four classifiers come from Prof. Moukafih's course: kNN (lecture 1),
logistic regression (lecture 3), SVM (support vector machines lecture) and
random forest (decision trees and ensemble methods). The scaler matters for
kNN and SVM (distances / RBF kernel) and for the regularized logistic
regression; random forest is scale-invariant, but keeping the same pipeline
makes every experiment identical apart from the classifier.

LDA and QDA (Gaussian discriminant analysis, lecture 4; added after the
supervision meeting) are compared in experiments/exp_extra.py. LDA uses the ``lsqr`` solver so that its
covariance can be shrunk; QDA estimates one covariance matrix per activity,
which needs shrinkage (``eigen`` solver): with 161 strongly correlated features
and only ~90-150 jumping windows per training fold, the unregularized
covariance of that class is not even full rank.
"""
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_model(name: str, seed: int = 42) -> Pipeline:
    """Return an untrained ``scaler -> classifier`` pipeline."""
    # Factories, so only the requested classifier is built (QDA's ``solver``
    # argument needs a recent scikit-learn; older versions still run the rest).
    classifiers = {
        "knn": lambda: KNeighborsClassifier(),
        "logreg": lambda: LogisticRegression(max_iter=2000, random_state=seed),
        "svm": lambda: SVC(random_state=seed),
        "random_forest": lambda: RandomForestClassifier(random_state=seed, n_jobs=-1),
        "lda": lambda: LinearDiscriminantAnalysis(solver="lsqr"),
        "qda": lambda: QuadraticDiscriminantAnalysis(solver="eigen"),
    }
    return Pipeline([("scaler", StandardScaler()), ("clf", classifiers[name]())])


def param_grid(name: str, config: dict) -> dict:
    """Prefix the config search space with ``clf__`` for GridSearchCV."""
    return {f"clf__{k}": v for k, v in config["models"][name].items()}
