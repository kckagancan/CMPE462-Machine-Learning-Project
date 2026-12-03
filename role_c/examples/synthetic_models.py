"""Train the Part 1 classifiers on a small five-class synthetic dataset."""

from typing import NamedTuple

import numpy as np

from common import CLASS_ORDER, SEED
from role_c.models import MODEL_NAMES, make_ensemble, make_model


class SyntheticSplit(NamedTuple):
    X_train: np.ndarray
    y_train: np.ndarray
    train_groups: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray


def make_synthetic_split(seed: int = SEED) -> SyntheticSplit:
    """Generate noisy observations from disjoint training and validation groups."""
    rng = np.random.default_rng(seed)
    n_classes = len(CLASS_ORDER)
    n_features = 12
    groups_per_class = 14
    train_groups_per_class = 10
    rows_per_group = 3

    class_centers = np.zeros((n_classes, n_features))
    class_indices = np.arange(n_classes)
    class_centers[class_indices, class_indices] = 3.5

    group_labels = np.repeat(class_indices, groups_per_class)
    group_offsets = rng.normal(0, 0.4, (len(group_labels), n_features))
    group_centers = class_centers[group_labels] + group_offsets
    sample_centers = np.repeat(group_centers, rows_per_group, axis=0)
    X = sample_centers + rng.normal(0, 0.8, sample_centers.shape)
    y = np.repeat(group_labels, rows_per_group)
    groups = np.repeat(np.arange(len(group_labels)), rows_per_group)

    is_train = (groups % groups_per_class) < train_groups_per_class
    return SyntheticSplit(X[is_train], y[is_train], groups[is_train], X[~is_train], y[~is_train])


def main() -> None:
    data = make_synthetic_split()
    models = {name: make_model(name) for name in MODEL_NAMES}
    models["soft_voting"] = make_ensemble()

    print(f"Synthetic data with {len(data.y_train)} training and {len(data.y_val)} validation rows")
    print("Probability column order", ", ".join(CLASS_ORDER))
    print(f"{'Model':<16} {'Validation accuracy':>20}")
    for name, model in models.items():
        model.fit(data.X_train, data.y_train, groups=data.train_groups)
        accuracy = np.mean(model.predict(data.X_val) == data.y_val)
        print(f"{name:<16} {accuracy:>20.1%}")


if __name__ == "__main__":
    main()
