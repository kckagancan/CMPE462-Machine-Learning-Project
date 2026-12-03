"""Shared array checks and probability column order for Role C models."""

import numpy as np
from numpy.typing import ArrayLike

from common import CLASS_ORDER


def validate_training_data(
    X: ArrayLike, y: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = _feature_matrix(X)
    labels = np.asarray(y)
    if labels.shape != (len(features),) or labels.dtype.kind not in "iu":
        raise ValueError("y must contain one integer class index per row of X")
    if np.any(labels < 0) or np.any(labels >= len(CLASS_ORDER)):
        raise ValueError("y contains a class index outside CLASS_ORDER")

    labels = labels.astype(np.intp, copy=False)
    observed_classes = np.unique(labels)
    if len(observed_classes) < 2:
        raise ValueError("Training requires at least two observed classes")
    return features, labels, observed_classes


def validate_prediction_data(X: ArrayLike, n_features: int) -> np.ndarray:
    features = _feature_matrix(X)
    if features.shape[1] != n_features:
        raise ValueError(f"X must contain {n_features} features, got {features.shape[1]}")
    return features


def align_probabilities(
    probabilities: np.ndarray, observed_classes: np.ndarray
) -> np.ndarray:
    """Insert zero columns for classes absent from training."""
    aligned = np.zeros((len(probabilities), len(CLASS_ORDER)), dtype=probabilities.dtype)
    aligned[:, observed_classes] = probabilities
    return aligned


def _feature_matrix(X: ArrayLike) -> np.ndarray:
    features = np.asarray(X)
    if features.ndim != 2 or not all(features.shape):
        raise ValueError("X must be a nonempty two-dimensional feature matrix")
    if features.dtype.kind not in "fiu":
        raise ValueError("X must contain finite real numbers")
    features = np.asarray(features, dtype=np.float64)
    if not np.isfinite(features).all():
        raise ValueError("X must contain finite real numbers")
    return features
