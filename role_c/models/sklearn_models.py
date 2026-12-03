"""Scikit-learn classifiers with probabilities in the shared class order."""

from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import CLASS_ORDER, SEED

from ._validation import (
    align_probabilities,
    validate_prediction_data,
    validate_training_data,
)


class _AlignedClassifier:
    @property
    def classes_(self) -> np.ndarray:
        """Integer labels corresponding to the probability output columns."""
        return np.arange(len(CLASS_ORDER))

    @property
    def observed_classes_(self) -> np.ndarray:
        return self._fitted_estimator().classes_.copy()

    @property
    def n_features_in_(self) -> int:
        return self._fitted_estimator().n_features_in_

    def predict(self, X: ArrayLike) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        estimator = self._fitted_estimator()
        X = validate_prediction_data(X, estimator.n_features_in_)
        return align_probabilities(estimator.predict_proba(X), estimator.classes_)

    def _fitted_estimator(self) -> GaussianNB | CalibratedClassifierCV:
        estimator = getattr(self, "estimator_", None)
        if estimator is None:
            raise NotFittedError(f"Fit {type(self).__name__} before predicting.")
        return estimator


class RBFSVMClassifier(_AlignedClassifier):
    """RBF SVM with sigmoid probabilities fitted using training-only folds."""

    def __init__(
        self, *, C: float = 1.0, gamma: float | str = "scale", seed: int = SEED
    ) -> None:
        self.C = C
        self.gamma = gamma
        self.seed = seed

    def fit(self, X: ArrayLike, y: ArrayLike, *, groups: ArrayLike | None = None) -> Self:
        """Use item IDs as groups to keep each item in one calibration fold."""
        X, y, classes = validate_training_data(X, y)
        folds = _calibration_folds(X, y, classes, groups, self.seed)
        svm = make_pipeline(StandardScaler(), SVC(C=self.C, gamma=self.gamma, kernel="rbf"))
        calibrated = CalibratedClassifierCV(
            estimator=svm, method="sigmoid", cv=folds, ensemble=False
        )
        self.estimator_ = calibrated.fit(X, y)
        return self


class GaussianNBClassifier(_AlignedClassifier):
    """Gaussian Naive Bayes for continuous feature vectors."""

    def __init__(self, *, var_smoothing: float = 1e-9) -> None:
        if not np.isfinite(var_smoothing) or var_smoothing <= 0:
            raise ValueError("var_smoothing must be positive and finite")
        self.var_smoothing = var_smoothing

    def fit(self, X: ArrayLike, y: ArrayLike, *, groups: ArrayLike | None = None) -> Self:
        """Fit the class distributions on the supplied rows."""
        X, y, _ = validate_training_data(X, y)
        self.estimator_ = GaussianNB(var_smoothing=self.var_smoothing).fit(X, y)
        return self

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        estimator = self._fitted_estimator()
        X = validate_prediction_data(X, estimator.n_features_in_)
        if estimator.epsilon_ == 0:
            # Constant training features have no class-conditional information.
            probabilities = np.broadcast_to(estimator.class_prior_, (len(X), len(estimator.classes_)))
        else:
            log_joint = estimator.predict_joint_log_proba(X)
            weights = np.exp(log_joint - log_joint.max(axis=1, keepdims=True))
            probabilities = weights / weights.sum(axis=1, keepdims=True)
        return align_probabilities(probabilities, estimator.classes_)


def _calibration_folds(
    X: np.ndarray,
    y: np.ndarray,
    classes: np.ndarray,
    groups: ArrayLike | None,
    seed: int,
) -> StratifiedKFold | list[tuple[np.ndarray, np.ndarray]]:
    if groups is None:
        folds = min(3, int(np.bincount(y)[classes].min()))
        if folds < 2:
            raise ValueError("SVM calibration requires at least two training rows per class")
        return StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    # Factorize IDs so both strings and integers work with the same splitter.
    groups = np.asarray(groups, dtype=object)
    if groups.shape != y.shape:
        raise ValueError("groups must contain one item ID per training row")
    group_codes, _ = pd.factorize(groups)
    if (group_codes < 0).any() or (groups == "").any():
        raise ValueError("groups must contain nonempty item IDs")

    groups_per_class = [np.unique(group_codes[y == label]).size for label in classes]
    for folds in range(min(3, *groups_per_class), 1, -1):
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(X, y, group_codes))
        if all(
            np.unique(y[train]).size == np.unique(y[calibration]).size == classes.size
            for train, calibration in splits
        ):
            return splits

    raise ValueError(
        "SVM calibration requires item-disjoint folds with every observed class in each fold"
    )
