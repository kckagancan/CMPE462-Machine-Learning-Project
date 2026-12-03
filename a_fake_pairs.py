"""Detect generated image–audio pairs and compare modalities (Task 2 Q3)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from common import DATA_DIR, SEED, load_feature_block, load_split


def fake_source(value: str) -> tuple[str, str]:
    team, separator, generator = value.partition(":")
    if not separator or not team or not generator:
        raise argparse.ArgumentTypeError("Expected TEAM:GENERATOR, verified to generate both modalities")
    return team, generator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "dataset.parquet")
    parser.add_argument("--splits", type=Path, default=DATA_DIR / "splits.csv")
    parser.add_argument("--features", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fake-source", action="append", type=fake_source, required=True)
    args = parser.parse_args()
    columns = ["item_id", "team_id", "provenance", "generator"]
    train = load_split("train", columns=columns, dataset_path=args.dataset, splits_path=args.splits)
    val = load_split("val", columns=columns, dataset_path=args.dataset, splits_path=args.splits)
    train_real = train["provenance"].eq("real").to_numpy()
    val_real = val["provenance"].eq("real").to_numpy()
    approved = pd.MultiIndex.from_frame(val[["team_id", "generator"]]).isin(args.fake_source)
    val_fake = val["provenance"].eq("synthetic").to_numpy() & approved
    selected = val_real | val_fake
    if not val_fake.any() or not val_real.any():
        raise ValueError("Validation must contain real pairs and pairs from confirmed fake sources")
    y = val_fake[selected]

    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    real_rows = train.loc[train_real, "item_id"]
    reference, calibration = next(splitter.split(real_rows, groups=real_rows))
    train_blocks, val_blocks = {}, {}
    for modality in ("image", "audio"):
        train_blocks[modality] = load_feature_block(
            args.features / f"{modality}_train.npz", train["sample_id"]
        )[train_real]
        val_blocks[modality] = load_feature_block(
            args.features / f"{modality}_val.npz", val["sample_id"]
        )[selected]
    train_blocks["image_audio"] = np.column_stack((train_blocks["image"], train_blocks["audio"]))
    val_blocks["image_audio"] = np.column_stack((val_blocks["image"], val_blocks["audio"]))

    results = []
    predictions = val.loc[selected].copy().assign(fake=y)
    for method, X in train_blocks.items():
        detector = IsolationForest(random_state=SEED).fit(X[reference])
        cutoff = float(np.quantile(-detector.score_samples(X[calibration]), .95))
        scores = -detector.score_samples(val_blocks[method])
        predicted = scores > cutoff
        predictions[f"{method}_score"] = scores
        predictions[f"{method}_fake"] = predicted
        results.append({"inputs": method, "real_pairs": int(val_real.sum()),
                        "fake_pairs": int(val_fake.sum()), "threshold": cutoff,
                        "balanced_accuracy": balanced_accuracy_score(y, predicted),
                        "fake_recall": recall_score(y, predicted),
                        "real_false_alarm_rate": float(predicted[~y].mean()),
                        "auroc": roc_auc_score(y, scores)})

    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.output / "fake_pair_metrics.csv", index=False)
    predictions.to_csv(args.output / "fake_pair_predictions.csv", index=False)


if __name__ == "__main__":
    main()
