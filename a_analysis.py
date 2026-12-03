"""Compare class similarities and test image-based outlier detection."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import normalize

from a_data import decode_image, image_batches, image_features
from common import CLASS_ORDER, DATA_DIR, SEED, load_feature_block, load_split


def load_image_rows(split: str, args: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray]:
    rows = load_split(split, columns=["label", "team_id", "item_id"], dataset_path=args.dataset,
                      splits_path=args.splits)
    features = load_feature_block(args.features / f"image_{split}.npz", rows["sample_id"])
    return rows, features


def write_similarity(train: pd.DataFrame, val: pd.DataFrame, train_X: np.ndarray,
                     val_X: np.ndarray, output: Path) -> np.ndarray:
    train_frame = pd.DataFrame(train_X).assign(label=train["label"], team_id=train["team_id"])
    val_frame = pd.DataFrame(val_X).assign(label=val["label"], team_id=val["team_id"])
    train_means = train_frame.groupby("label").mean(numeric_only=True).reindex(CLASS_ORDER)
    val_means = val_frame.groupby("label").mean(numeric_only=True).reindex(CLASS_ORDER)
    if train_means.isna().any().any():
        raise ValueError("The image baseline requires all classes in the training split")
    matrix = pd.DataFrame(val_means.to_numpy() @ train_means.to_numpy().T,
                          index=val_means.index, columns=train_means.index)
    matrix.to_csv(output / "class_cosine_similarity.csv")

    group_columns = ["label", "team_id"]
    summaries = []
    for label in CLASS_ORDER:
        train_groups = train_frame.loc[train_frame["label"].eq(label)].groupby("team_id")
        val_groups = val_frame.loc[val_frame["label"].eq(label)].groupby("team_id")
        similarities = val_groups.mean(numeric_only=True) @ train_groups.mean(numeric_only=True).T
        summaries.extend({"label": label, "val_team": val_team, "train_team": train_team,
                          "cosine_similarity": value}
                         for (val_team, train_team), value in similarities.stack().items())
    pd.DataFrame(summaries).to_csv(output / "same_class_team_similarity.csv", index=False)
    return normalize(train_means.to_numpy())


def centroid_distance(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return np.clip(1 - (X @ centers.T).max(axis=1), 0, 2)


def pixel_noise_score(image: Image.Image) -> float:
    """Estimate fine-scale noise from diagonal differences of 2x2 pixel tiles."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    height, width = gray.shape
    even = gray[:height - height % 2, :width - width % 2]
    if not even.size:
        raise ValueError("Noise estimation requires an image at least 2x2 pixels")
    diagonal = (even[::2, ::2] - even[::2, 1::2] - even[1::2, ::2] + even[1::2, 1::2]) / 2
    return float(np.median(np.abs(diagonal - np.median(diagonal))) / .6745)


def validation_noise_scores(val: pd.DataFrame, dataset_path: Path) -> np.ndarray:
    return np.array([pixel_noise_score(decode_image(payload))
                     for _, payload in image_batches(dataset_path, val["sample_id"].tolist())])


def test_corruptions(test: pd.DataFrame, dataset_path: Path):
    rng = np.random.default_rng(SEED)
    count = max(1, len(test) // 4)
    test_ids = test["sample_id"].tolist()
    corrupted_ids = [test_ids[index] for index in np.sort(rng.choice(len(test), count, replace=False))]
    position = {sample_id: index for index, sample_id in enumerate(corrupted_ids)}
    changed_features, clean_noise, changed_noise = {}, {}, {}
    for sample_id, payload in image_batches(dataset_path, test_ids):
        image = decode_image(payload)
        clean_noise[sample_id] = pixel_noise_score(image)
        if sample_id not in position:
            continue
        pixels = np.asarray(image, dtype=np.float32)
        noise = np.random.default_rng([SEED, position[sample_id]]).normal(0, 45, pixels.shape)
        corrupted = Image.fromarray(np.clip(pixels + noise, 0, 255).astype(np.uint8))
        changed_features[sample_id] = image_features(corrupted)
        changed_noise[sample_id] = pixel_noise_score(corrupted)
    return (corrupted_ids, normalize(np.stack([changed_features[sid] for sid in corrupted_ids])),
            np.array([clean_noise[sid] for sid in test_ids]),
            np.array([changed_noise[sid] for sid in corrupted_ids]))


def compare_outliers(args: argparse.Namespace, centers: np.ndarray,
                     forest: IsolationForest, cutoffs: dict[str, float]) -> None:
    test, features = load_image_rows("test", args)
    clean_X = normalize(features)
    corrupted_ids, corrupted_X, clean_noise, corrupted_noise = test_corruptions(test, args.dataset)
    print(f"Evaluating {len(corrupted_ids)} noise-corrupted images from {len(test)} test rows")
    scores = {
        "class_centroid": (centroid_distance(clean_X, centers), centroid_distance(corrupted_X, centers)),
        "isolation_forest": (-forest.score_samples(clean_X), -forest.score_samples(corrupted_X)),
        "pixel_noise": (clean_noise, corrupted_noise),
    }
    summary = []
    details = pd.DataFrame({"sample_id": corrupted_ids})
    clean_partners = pd.Index(test["sample_id"]).get_indexer(corrupted_ids)
    for method, (clean, corrupt) in scores.items():
        threshold = cutoffs[method]
        summary.append({"method": method, "threshold": threshold, "clean_total": len(clean),
                        "clean_flagged": int((clean > threshold).sum()),
                        "corrupted_total": len(corrupt), "corrupted_detected": int((corrupt > threshold).sum())})
        details[f"{method}_clean_score"] = clean[clean_partners]
        details[f"{method}_corrupted_score"] = corrupt
        details[f"{method}_detected"] = corrupt > threshold
    pd.DataFrame(summary).to_csv(args.output / "corrupted_test_summary.csv", index=False)
    details.to_csv(args.output / "corrupted_test_samples.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "dataset.parquet")
    parser.add_argument("--splits", type=Path, default=DATA_DIR / "splits.csv")
    parser.add_argument("--features", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--corrupt-test", action="store_true", help="Run the final Q4 test evaluation")
    args = parser.parse_args()

    train, train_X = load_image_rows("train", args)
    val, val_X = load_image_rows("val", args)
    train_X, val_X = normalize(train_X), normalize(val_X)
    args.output.mkdir(parents=True, exist_ok=True)
    centers = write_similarity(train, val, train_X, val_X, args.output)
    forest = IsolationForest(random_state=SEED).fit(train_X)
    val_scores = {"class_centroid": centroid_distance(val_X, centers),
                  "isolation_forest": -forest.score_samples(val_X)}
    cutoffs = {name: float(np.quantile(scores, .95)) for name, scores in val_scores.items()}
    for name, scores in val_scores.items():
        val[f"{name}_score"] = scores
        val[f"{name}_flagged"] = scores > cutoffs[name]
    val.sort_values("class_centroid_score", ascending=False).to_csv(
        args.output / "validation_outliers.csv", index=False
    )
    if args.corrupt_test:
        cutoffs["pixel_noise"] = float(np.quantile(validation_noise_scores(val, args.dataset), .95))
        compare_outliers(args, centers, forest, cutoffs)


if __name__ == "__main__":
    main()
