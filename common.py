"""Shared data and feature interfaces for the Backpack Inventory project."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd


CLASS_ORDER = ("pencil", "pen", "eraser", "notebook", "sharpener")
CLASS_TO_INDEX = {label: index for index, label in enumerate(CLASS_ORDER)}
SPLITS = ("train", "val", "test")
SEED = 462
FEATURE_DIMENSION_RANGE = (11, 499)
DATA_DIR = Path(__file__).resolve().parent / "data"


def load_split(
    split: str,
    *,
    columns: Sequence[str] | None = None,
    dataset_path: str | Path = DATA_DIR / "dataset.parquet",
    splits_path: str | Path = DATA_DIR / "splits.csv",
) -> pd.DataFrame:
    """Return rows in manifest order, retaining sample_id with any projection."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")

    assignments = pd.read_csv(
        splits_path, usecols=["sample_id", "split"], dtype=str, keep_default_na=False
    )
    if assignments["sample_id"].eq("").any() or assignments["sample_id"].duplicated().any():
        raise ValueError("Split manifest sample_id values must be nonempty and unique")
    if set(assignments["split"]) != set(SPLITS):
        raise ValueError(f"Split manifest must contain exactly {SPLITS}")

    metadata = pd.read_parquet(dataset_path, columns=["sample_id", "item_id", "label"])
    if metadata.isna().any().any() or metadata.eq("").any().any():
        raise ValueError("Dataset sample IDs, item IDs, and labels must be nonempty")
    if set(metadata["label"]) - set(CLASS_ORDER):
        raise ValueError("Dataset contains labels outside CLASS_ORDER")
    if set(assignments["sample_id"]) != set(metadata["sample_id"]):
        raise ValueError("The split manifest and dataset contain different sample IDs")

    matched = assignments.merge(metadata, on="sample_id", validate="one_to_one")
    if matched.groupby("item_id")["split"].nunique().gt(1).any():
        raise ValueError("An item appears in more than one split")

    sample_ids = assignments.loc[assignments["split"] == split, "sample_id"].tolist()
    projection = None if columns is None else list(dict.fromkeys(("sample_id", *columns)))
    rows = pd.read_parquet(
        dataset_path, columns=projection, filters=[("sample_id", "in", sample_ids)]
    )
    return rows.set_index("sample_id", drop=False).loc[sample_ids].reset_index(drop=True)


def save_feature_block(path: str | Path, sample_ids: Sequence[str], X: np.ndarray) -> None:
    """Save one numeric feature row per sample as an NPZ block."""
    sample_ids = np.asarray(sample_ids, dtype=str)
    X = np.asarray(X, dtype=np.float32)
    _validate_block(sample_ids, X)
    with Path(path).open("wb") as file:
        np.savez_compressed(file, sample_ids=sample_ids, X=X)


def load_feature_block(
    path: str | Path, expected_sample_ids: Sequence[str]
) -> np.ndarray:
    """Read a block and align its rows to the requested split's sample IDs."""
    with np.load(path, allow_pickle=False) as block:
        sample_ids, X = block["sample_ids"], block["X"]
    _validate_block(sample_ids, X)

    stored = pd.Index(sample_ids)
    expected = pd.Index(expected_sample_ids)
    positions = stored.get_indexer(expected)
    if not expected.is_unique or len(stored) != len(expected) or (positions < 0).any():
        raise ValueError("Feature block IDs do not match the requested split")
    return X[positions]


def _validate_block(sample_ids: np.ndarray, X: np.ndarray) -> None:
    if sample_ids.ndim != 1 or sample_ids.dtype.kind != "U" or len(sample_ids) == 0:
        raise ValueError("Feature block sample_ids must be a nonempty string array")
    if (sample_ids == "").any() or not pd.Index(sample_ids).is_unique:
        raise ValueError("Feature block sample IDs must be nonempty and unique")
    if X.ndim != 2 or X.shape[0] != len(sample_ids) or X.shape[1] == 0:
        raise ValueError("Feature block must have one nonempty vector per sample ID")
    if X.dtype.kind not in "fiu" or not np.isfinite(X).all():
        raise ValueError("Feature vectors must contain finite real numbers")
