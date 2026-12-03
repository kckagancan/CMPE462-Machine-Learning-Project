"""Metrics and sample-level predictions in the project's class order."""

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from common import CLASS_ORDER


def metric_rows(
    split: str, model: str, y: np.ndarray, probabilities: np.ndarray
) -> list[dict[str, object]]:
    """Return one overall row followed by one row per canonical class.

    Overall precision, recall, and F1 are macro averages across all classes.
    Per-class accuracy uses one-vs-rest labels. Macro AUC averages the classes
    that have both positive and negative examples in the split.
    """
    labels, probabilities = _checked_outputs(y, probabilities)
    predicted = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=np.arange(len(CLASS_ORDER)), zero_division=0
    )
    class_rows = []
    auc_scores = []
    for index, class_name in enumerate(CLASS_ORDER):
        positive = labels == index
        auc = None
        if 0 < support[index] < len(labels):
            auc = float(roc_auc_score(positive, probabilities[:, index]))
            auc_scores.append(auc)
        class_rows.append(
            {
                "split": split,
                "model": model,
                "scope": "class",
                "class_name": class_name,
                "support": int(support[index]),
                "accuracy": float(np.mean(positive == (predicted == index))),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "auc": auc,
            }
        )

    overall = {
        "split": split,
        "model": model,
        "scope": "overall",
        "class_name": None,
        "support": len(labels),
        "accuracy": float(np.mean(labels == predicted)),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
        "auc": float(np.mean(auc_scores)) if auc_scores else None,
    }
    return [overall, *class_rows]


def prediction_frame(
    split: str,
    model: str,
    sample_ids: np.ndarray,
    y: np.ndarray,
    probabilities: np.ndarray,
) -> pd.DataFrame:
    """Build a row per sample without changing the split manifest order."""
    labels, probabilities = _checked_outputs(y, probabilities)
    sample_ids = np.asarray(sample_ids)
    if sample_ids.shape != labels.shape:
        raise ValueError("sample_ids must contain one ID per prediction")

    class_names = np.asarray(CLASS_ORDER)
    columns = {
        "sample_id": sample_ids,
        "split": split,
        "model": model,
        "true_label": class_names[labels],
        "predicted_label": class_names[probabilities.argmax(axis=1)],
    }
    columns.update(
        {f"prob_{name}": probabilities[:, index] for index, name in enumerate(CLASS_ORDER)}
    )
    return pd.DataFrame(columns)


def _checked_outputs(
    y: np.ndarray, probabilities: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(y)
    probabilities = np.asarray(probabilities)
    if labels.ndim != 1 or labels.size == 0 or labels.dtype.kind not in "iu":
        raise ValueError("y must contain a nonempty vector of integer class indices")
    if np.any(labels < 0) or np.any(labels >= len(CLASS_ORDER)):
        raise ValueError("y contains a class index outside CLASS_ORDER")
    if probabilities.shape != (len(labels), len(CLASS_ORDER)):
        raise ValueError("probabilities must contain one value per sample and class")
    if probabilities.dtype.kind not in "fiu" or not np.isfinite(probabilities).all():
        raise ValueError("probabilities must contain finite real numbers")
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("probabilities must be in [0, 1]")
    if not np.allclose(probabilities.sum(axis=1), 1.0):
        raise ValueError("probabilities must sum to one in each row")
    return labels, probabilities
