"""Multinomial logistic regression implemented with NumPy."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from common import CLASS_ORDER

from ._validation import align_probabilities, validate_prediction_data, validate_training_data


def _log_softmax(scores: np.ndarray) -> np.ndarray:
    centered_scores = scores - scores.max(axis=1, keepdims=True)
    return centered_scores - np.log(np.exp(centered_scores).sum(axis=1, keepdims=True))


class SoftmaxRegression:
    """Fit a linear softmax classifier with train-fitted feature standardization.

    `coef_` and `intercept_` follow `observed_classes_`. Coefficients are in
    standardized feature units. Probability columns always follow `CLASS_ORDER`.
    """

    def __init__(
        self,
        *,
        l2: float = 0.01,
        learning_rate: float = 1.0,
        max_iter: int = 500,
        tol: float = 1e-6,
    ) -> None:
        if not np.isfinite(l2) or l2 < 0:
            raise ValueError("l2 must be finite and nonnegative")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if (
            isinstance(max_iter, (bool, np.bool_))
            or not isinstance(max_iter, (int, np.integer))
            or max_iter < 1
        ):
            raise ValueError("max_iter must be a positive integer")
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("tol must be finite and positive")

        self.l2 = l2
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X: ArrayLike, y: ArrayLike, *, groups: ArrayLike | None = None) -> Self:
        features, labels, observed_classes = validate_training_data(X, y)
        mean = features.mean(axis=0)
        scale = features.std(axis=0)
        scale[scale == 0.0] = 1.0
        design = np.column_stack(((features - mean) / scale, np.ones(len(labels))))
        targets = np.searchsorted(observed_classes, labels)

        weights, n_iter = self._fit_weights(design, targets, len(observed_classes))
        self.classes_ = np.arange(len(CLASS_ORDER))
        self.observed_classes_ = observed_classes
        self.feature_mean_ = mean
        self.feature_scale_ = scale
        self.coef_ = weights[:-1].T.copy()
        self.intercept_ = weights[-1].copy()
        self.n_iter_ = n_iter
        self.n_features_in_ = features.shape[1]
        return self

    def _fit_weights(
        self, design: np.ndarray, targets: np.ndarray, class_count: int
    ) -> tuple[np.ndarray, int]:
        weights = np.zeros((design.shape[1], class_count))
        rows = np.arange(len(targets))

        def objective(candidate: np.ndarray) -> tuple[float, np.ndarray]:
            # For 2-D products, dot avoids spurious matmul warnings on Accelerate.
            log_proba = _log_softmax(np.dot(design, candidate))
            cross_entropy = -log_proba[rows, targets].mean()
            penalty = 0.5 * self.l2 * np.square(candidate[:-1]).sum()
            return cross_entropy + penalty, log_proba

        loss, log_proba = objective(weights)
        step = self.learning_rate
        n_iter = 0
        for _ in range(self.max_iter):
            residuals = np.exp(log_proba)
            residuals[rows, targets] -= 1.0
            gradient = np.dot(design.T, residuals) / len(targets)
            gradient[:-1] += self.l2 * weights[:-1]
            if np.abs(gradient).max() <= self.tol:
                break

            # Backtrack until the regularized loss decreases sufficiently.
            gradient_norm_squared = np.square(gradient).sum()
            step = min(self.learning_rate, step * 2.0)
            for _ in range(50):
                candidate = weights - step * gradient
                candidate_loss, candidate_log_proba = objective(candidate)
                if candidate_loss <= loss - 1e-4 * step * gradient_norm_squared:
                    weights, loss, log_proba = candidate, candidate_loss, candidate_log_proba
                    break
                step *= 0.5
            else:
                raise ValueError("Softmax optimization could not find a finite descent step")
            n_iter += 1

        return weights, n_iter

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        if not hasattr(self, "n_features_in_"):
            raise ValueError("SoftmaxRegression must be fitted before predicting")
        features = validate_prediction_data(X, self.n_features_in_)
        standardized = (features - self.feature_mean_) / self.feature_scale_
        scores = np.dot(standardized, self.coef_.T) + self.intercept_
        return align_probabilities(np.exp(_log_softmax(scores)), self.observed_classes_)

    def predict(self, X: ArrayLike) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)
