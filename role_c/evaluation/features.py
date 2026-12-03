"""Load and align the four feature blocks for one official split."""

from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from common import CLASS_TO_INDEX, FEATURE_DIMENSION_RANGE, load_feature_block, load_split


BLOCK_NAMES = ("image", "audio", "text", "attributes")


@dataclass(frozen=True, eq=False)
class FeatureSplit:
    """Features, labels, and identifiers in manifest order."""

    sample_ids: np.ndarray
    item_ids: np.ndarray
    X: np.ndarray
    y: np.ndarray
    block_dimensions: dict[str, int]


def load_feature_split(
    split: str,
    *,
    dataset_path: str | Path,
    splits_path: str | Path,
    features_dir: str | Path,
) -> FeatureSplit:
    """Load a split and concatenate blocks in image, audio, text, attributes order."""
    rows = load_split(
        split,
        columns=("item_id", "label"),
        dataset_path=dataset_path,
        splits_path=splits_path,
    )
    sample_ids = rows["sample_id"].to_numpy(dtype=str)

    blocks = {}
    for name in BLOCK_NAMES:
        path = Path(features_dir) / f"{name}_{split}.npz"
        try:
            blocks[name] = load_feature_block(path, sample_ids)
        except (ValueError, KeyError, BadZipFile) as exc:
            raise ValueError(f"Invalid {name} feature block for {split!r} at {path}: {exc}") from exc

    block_dimensions = {name: block.shape[1] for name, block in blocks.items()}
    total = sum(block_dimensions.values())
    minimum, maximum = FEATURE_DIMENSION_RANGE
    if not minimum <= total <= maximum:
        raise ValueError(
            f"Split {split!r} has {total} combined features in {features_dir}; "
            f"expected {minimum}–{maximum}"
        )

    return FeatureSplit(
        sample_ids=sample_ids,
        item_ids=rows["item_id"].to_numpy(dtype=str),
        X=np.concatenate(tuple(blocks.values()), axis=1),
        y=rows["label"].map(CLASS_TO_INDEX).to_numpy(dtype=np.intp),
        block_dimensions=block_dimensions,
    )
