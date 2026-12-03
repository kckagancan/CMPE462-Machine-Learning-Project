"""Dataset overview and image features (Task 1 Q1)."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as arrow_dataset
from PIL import Image, ImageOps

from common import CLASS_ORDER, DATA_DIR, SEED, SPLITS, load_split, save_feature_block


CELL_SIZE = 24
CELLS = 3
ORIENTATIONS = 9
COLOR_BINS = 8
IMAGE_DIM = (CELLS - 1) ** 2 * 4 * ORIENTATIONS + 3 * COLOR_BINS
ATTRIBUTES = ["length_cm", "weight_g", "color", "material", "price_try"]


def make_dev_splits(dataset_path: Path, splits_path: Path) -> None:
    """Build a stratified 60/20/20 item split for the T15 development data."""
    rows = pd.read_parquet(dataset_path, columns=["sample_id", "item_id", "team_id", "label"])
    items = rows[["item_id", "label"]].drop_duplicates().sort_values("item_id")
    if set(rows["team_id"]) != {"T15"} or items["item_id"].duplicated().any():
        raise ValueError("Development splits require the T15 dataset with one label per item")
    rng = np.random.default_rng(SEED)
    split_by_item = {}
    for label in CLASS_ORDER:
        item_ids = items.loc[items["label"] == label, "item_id"].to_numpy()
        if len(item_ids) != 10:
            raise ValueError(f"Expected 10 T15 items for {label}")
        for split, ids in zip(SPLITS, np.split(rng.permutation(item_ids), (6, 8))):
            split_by_item.update(dict.fromkeys(ids, split))

    manifest = rows[["sample_id"]].assign(split=rows["item_id"].map(split_by_item))
    if manifest["split"].isna().any() or manifest["sample_id"].duplicated().any():
        raise ValueError("Cannot build a unique split assignment for every sample")
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    with splits_path.open("x", encoding="utf-8", newline="") as file:
        manifest.sort_values("sample_id").to_csv(file, index=False)


def image_batches(dataset_path: Path, sample_ids: list[str]):
    dataset = arrow_dataset.dataset(dataset_path, format="parquet")
    batches = dataset.to_batches(
        columns=["sample_id", "image"],
        filter=arrow_dataset.field("sample_id").isin(sample_ids),
        batch_size=32,
        batch_readahead=1,
        fragment_readahead=1,
    )
    for batch in batches:
        yield from zip(batch.column("sample_id").to_pylist(), batch.column("image").to_pylist())


def decode_image(payload: bytes | dict) -> Image.Image:
    if isinstance(payload, dict):
        payload = payload.get("bytes")
    if not isinstance(payload, bytes) or not payload:
        raise ValueError("Expected image bytes embedded in the Parquet file")
    with Image.open(BytesIO(payload)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def image_features(image: Image.Image) -> np.ndarray:
    """Return 144 HOG values and 24 normalized RGB histogram bins."""
    size = CELL_SIZE * CELLS
    resized = ImageOps.contain(image.convert("RGB"), (size, size), Image.Resampling.LANCZOS)
    rgb = np.asarray(resized, dtype=np.uint8)
    color = np.concatenate([
        np.bincount(channel.ravel() // (256 // COLOR_BINS), minlength=COLOR_BINS) / channel.size
        for channel in rgb.transpose(2, 0, 1)
    ])

    gray = np.asarray(resized.convert("L"), dtype=np.float32)
    pad = [(gap // 2, gap - gap // 2) for gap in (size - gray.shape[0], size - gray.shape[1])]
    dy, dx = np.gradient(np.pad(gray, pad, mode="edge"))
    magnitude = np.hypot(dx, dy)
    bin_position = (np.arctan2(dy, dx) % np.pi) * (ORIENTATIONS / np.pi)
    lower = np.floor(bin_position).astype(np.intp)
    fraction = bin_position - lower
    histograms = np.zeros((CELLS, CELLS, ORIENTATIONS), dtype=np.float32)
    for row in range(CELLS):
        vertical = slice(row * CELL_SIZE, (row + 1) * CELL_SIZE)
        for col in range(CELLS):
            horizontal = slice(col * CELL_SIZE, (col + 1) * CELL_SIZE)
            cell = (vertical, horizontal)
            indices = lower[cell].ravel()
            weights = magnitude[cell].ravel()
            upper_weights = fraction[cell].ravel()
            histograms[row, col] = np.bincount(
                indices % ORIENTATIONS, weights * (1 - upper_weights), minlength=ORIENTATIONS
            ) + np.bincount(
                (indices + 1) % ORIENTATIONS, weights * upper_weights, minlength=ORIENTATIONS
            )

    blocks = []
    for row in range(CELLS - 1):
        for col in range(CELLS - 1):
            block = histograms[row:row + 2, col:col + 2].ravel()
            clipped = np.minimum(block / max(np.linalg.norm(block), 1e-6), 0.2)
            blocks.append(clipped / max(np.linalg.norm(clipped), 1e-6))
    return np.concatenate([*blocks, color]).astype(np.float32)


def _extract_image_row(row: tuple[str, bytes | dict]) -> tuple[str, np.ndarray]:
    sample_id, payload = row
    try:
        return sample_id, image_features(decode_image(payload))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot extract features for image {sample_id!r}") from error


def extract_image_blocks(dataset_path: Path, splits_path: Path, output: Path,
                         splits: tuple[str, ...] = SPLITS) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as workers:
        for split in splits:
            rows = load_split(split, columns=[], dataset_path=dataset_path, splits_path=splits_path)
            sample_ids = rows["sample_id"].tolist()
            positions = {sample_id: index for index, sample_id in enumerate(sample_ids)}
            vectors = np.empty((len(sample_ids), IMAGE_DIM), dtype=np.float32)
            images = image_batches(dataset_path, sample_ids)
            while batch := list(islice(images, 32)):
                for sample_id, vector in workers.map(_extract_image_row, batch):
                    vectors[positions.pop(sample_id)] = vector
            if positions:
                raise ValueError(f"Missing {len(positions)} images from {split}")
            path = output / f"image_{split}.npz"
            save_feature_block(path, sample_ids, vectors)
            print(f"{path}: {vectors.shape[0]} samples x {vectors.shape[1]} features", flush=True)


def describe_dataset(dataset_path: Path, splits_path: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    columns = ["item_id", "label", "team_id", "provenance", *ATTRIBUTES]
    rows = pd.read_parquet(dataset_path, columns=columns)
    for group, name in (("label", "samples_by_class"), ("team_id", "samples_by_team")):
        counts = rows.groupby([group, "provenance"]).size().unstack(fill_value=0)
        counts.reindex(columns=["real", "synthetic"], fill_value=0).assign(
            total=counts.sum(axis=1), items=rows.groupby(group)["item_id"].nunique()
        ).to_csv(output / f"{name}.csv")
    rows.groupby(["team_id", "label", "provenance"]).size().rename("samples").to_csv(
        output / "samples_by_team_and_class.csv"
    )
    train = load_split("train", columns=columns, dataset_path=dataset_path, splits_path=splits_path)
    examples = train.loc[train["provenance"].eq("real")].groupby("label", sort=False).head(1)
    example_files = {row.sample_id: f"example_{row.label}.jpg" for row in examples.itertuples()}
    for sample_id, payload in image_batches(dataset_path, list(example_files)):
        image = decode_image(payload)
        image.thumbnail((480, 480))
        image.save(output / example_files[sample_id], quality=90)
    examples.assign(image_file=examples["sample_id"].map(example_files)).to_csv(
        output / "class_examples.csv", index=False
    )
    print(f"{len(rows)} samples from {rows['item_id'].nunique()} items; {len(examples)} class examples")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "dataset.parquet")
    parser.add_argument("--splits", type=Path, default=DATA_DIR / "splits.csv")
    commands = parser.add_subparsers(dest="command", required=True)
    dev = commands.add_parser("dev-splits")
    dev.add_argument("--output", type=Path, required=True)
    for command in ("describe", "extract"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "dev-splits":
        make_dev_splits(args.dataset, args.output)
    elif args.command == "describe":
        describe_dataset(args.dataset, args.splits, args.output)
    else:
        extract_image_blocks(args.dataset, args.splits, args.output)


if __name__ == "__main__":
    main()
