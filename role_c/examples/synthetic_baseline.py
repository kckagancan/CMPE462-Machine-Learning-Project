"""Run the Part 2 baseline against generated Parquet, CSV and NPZ inputs."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from common import CLASS_ORDER, SEED, save_feature_block
from role_c.evaluation.baseline import evaluate_test, run_baseline


BLOCK_DIMENSIONS = {"image": 5, "audio": 4, "text": 3, "attributes": 2}


@dataclass(frozen=True)
class SyntheticInputs:
    """Synthetic feature rows and their matching split manifests."""

    dataset_path: Path
    splits_path: Path
    features_dir: Path
    manifest: pd.DataFrame
    feature_rows: pd.DataFrame

    def write_feature_split(self, split: str, *, seed: int = SEED) -> None:
        rng = np.random.default_rng(seed)
        sample_ids = self.manifest.loc[self.manifest["split"] == split, "sample_id"].to_numpy()
        features = self.feature_rows.loc[sample_ids].to_numpy()
        start = 0
        for block, dimension in BLOCK_DIMENSIONS.items():
            order = rng.permutation(len(sample_ids))
            end = start + dimension
            save_feature_block(
                self.features_dir / f"{block}_{split}.npz",
                sample_ids[order],
                features[order, start:end],
            )
            start = end


def write_synthetic_inputs(directory: Path, *, seed: int = SEED) -> SyntheticInputs:
    """Write train and validation blocks, leaving test blocks for the final run."""
    rng = np.random.default_rng(seed)
    n_features = sum(BLOCK_DIMENSIONS.values())
    n_classes = len(CLASS_ORDER)
    rows_per_item = 3
    groups_per_split = {"train": 8, "val": 3, "test": 3}
    groups_per_class = sum(groups_per_split.values())

    group_labels = np.repeat(CLASS_ORDER, groups_per_class)
    class_splits = np.repeat(list(groups_per_split), list(groups_per_split.values()))
    group_splits = np.tile(class_splits, n_classes)
    class_centers = rng.normal(0, 0.85, (n_classes, n_features))
    group_centers = np.repeat(class_centers, groups_per_class, axis=0)
    group_centers += rng.normal(0, 0.35, group_centers.shape)
    row_centers = np.repeat(group_centers, rows_per_item, axis=0)
    features = row_centers + rng.normal(0, 0.85, row_centers.shape)

    sample_ids = [f"sample-{i:04d}" for i in range(len(features))]
    item_ids = [f"item-{i:03d}" for i in range(len(group_centers))]
    rows = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "item_id": np.repeat(item_ids, rows_per_item),
            "label": np.repeat(group_labels, rows_per_item),
        }
    )
    manifest = pd.DataFrame(
        {"sample_id": sample_ids, "split": np.repeat(group_splits, rows_per_item)}
    ).iloc[rng.permutation(len(sample_ids))]

    inputs = SyntheticInputs(
        directory / "dataset.parquet",
        directory / "splits.csv",
        directory / "features",
        manifest,
        pd.DataFrame(features, index=sample_ids, dtype=np.float32),
    )
    inputs.features_dir.mkdir(parents=True)
    rows.to_parquet(inputs.dataset_path, index=False)
    inputs.manifest.to_csv(inputs.splits_path, index=False)
    inputs.write_feature_split("train", seed=seed)
    inputs.write_feature_split("val", seed=seed + 1)
    return inputs


def main() -> None:
    with TemporaryDirectory(prefix="cmpe462-synthetic-baseline-") as temporary:
        directory = Path(temporary)
        inputs = write_synthetic_inputs(directory)
        output = directory / "reference"
        reference = run_baseline(
            dataset_path=inputs.dataset_path,
            splits_path=inputs.splits_path,
            features_dir=inputs.features_dir,
            output_dir=output,
        )
        inputs.write_feature_split("test", seed=SEED + 2)
        test_output = evaluate_test(output)
        metrics = pd.concat(
            [pd.read_csv(output / "metrics.csv"), pd.read_csv(test_output / "metrics.csv")],
            ignore_index=True,
        )
        overall = metrics.loc[metrics["scope"] == "overall", ["split", "model", "accuracy", "f1"]]
        print("Synthetic reference baseline")
        print(overall.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
        print(f"Selected on validation macro F1: {reference['best_model']}")


if __name__ == "__main__":
    main()
