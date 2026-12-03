"""Equal-weight soft voting over classifiers with the shared class order."""

from collections.abc import Callable, Mapping
from typing import Protocol, Self

import numpy as np
from numpy.typing import ArrayLike

from common import CLASS_ORDER

from ._validation import validate_prediction_data, validate_training_data


class Classifier(Protocol):
    """Estimator interface shared with C's experiments and B's PCA runs."""

    def fit(self, X: ArrayLike, y: ArrayLike, *, groups: ArrayLike | None = None) -> Self: ...

    def predict(self, X: ArrayLike) -> np.ndarray: ...

    def predict_proba(self, X: ArrayLike) -> np.ndarray: ...


class SoftVotingEnsemble:
    """Fit fresh members and give each an equal vote in probability space."""

    def __init__(self, members: Mapping[str, Callable[[], Classifier]]) -> None:
        if not members:
            raise ValueError("An ensemble requires at least one classifier")
        self._members = dict(members)

    def fit(self, X: ArrayLike, y: ArrayLike, *, groups: ArrayLike | None = None) -> Self:
        features, labels, observed_classes = validate_training_data(X, y)
        models = {
            name: create_model().fit(features, labels, groups=groups)
            for name, create_model in self._members.items()
        }
        self.models_ = models
        self.n_features_in_ = features.shape[1]
        self.classes_ = np.arange(len(CLASS_ORDER))
        self.observed_classes_ = observed_classes
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        if not hasattr(self, "models_"):
            raise ValueError("Fit the ensemble before predicting")
        features = validate_prediction_data(X, self.n_features_in_)
        probabilities = [model.predict_proba(features) for model in self.models_.values()]
        return np.mean(probabilities, axis=0)
