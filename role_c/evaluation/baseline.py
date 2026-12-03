"""Select reference classifiers on validation and evaluate frozen settings on test."""

import argparse
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid

from common import CLASS_ORDER, DATA_DIR, SEED
from role_c.models import MODEL_NAMES, make_ensemble, make_model
from role_c.models.ensemble import Classifier

from .features import FeatureSplit, load_feature_split
from .metrics import metric_rows, prediction_frame


ENSEMBLE_NAME = "soft_voting"
MODEL_PARAMETER_GRIDS = {
    "softmax": {
        "l2": [0.01, 0.001, 0.1],
        "learning_rate": [1.0],
        "max_iter": [500],
        "tol": [1e-6],
    },
    "rbf_svm": {"C": [1.0, 0.5, 4.0], "gamma": ["scale", 0.01]},
    "gaussian_nb": {"var_smoothing": [1e-9, 1e-7, 1e-5]},
}


def run_baseline(
    *,
    dataset_path: str | Path = DATA_DIR / "dataset.parquet",
    splits_path: str | Path = DATA_DIR / "splits.csv",
    features_dir: str | Path = "artifacts",
    output_dir: str | Path,
    seed: int = SEED,
) -> dict:
    """Fit candidates on train, select on validation and save a reusable reference."""
    paths = {
        "dataset_path": str(Path(dataset_path).resolve()),
        "splits_path": str(Path(splits_path).resolve()),
        "features_dir": str(Path(features_dir).resolve()),
    }
    manifest = Path(paths["splits_path"])
    manifest_sha256 = sha256(manifest.read_bytes()).hexdigest()

    with _new_output_directory(Path(output_dir)) as output:
        train = load_feature_split("train", **paths)
        validation = load_feature_split("val", **paths)
        _check_block_dimensions("val", validation, train.block_dimensions)

        settings, tuning = _select_settings(train, validation, seed)
        models = _fit_reference_models(train, settings, seed)
        metrics = _write_scores(output, models, {"train": train, "val": validation})
        validation_scores = {
            row.model: {"accuracy": row.accuracy, "macro_f1": row.f1}
            for row in metrics.itertuples(index=False)
            if row.split == "val" and row.scope == "overall"
        }
        validation_f1 = {name: scores["macro_f1"] for name, scores in validation_scores.items()}
        reference = {
            "class_order": list(CLASS_ORDER),
            "seed": seed,
            "selection_metric": "validation_macro_f1",
            "paths": paths,
            "manifest_sha256": manifest_sha256,
            "train_sha256": _training_fingerprint(train),
            "block_dimensions": train.block_dimensions,
            "model_settings": settings,
            "best_model": max(validation_f1, key=validation_f1.__getitem__),
            "best_single_model": max(MODEL_NAMES, key=validation_f1.__getitem__),
            "validation": validation_scores,
        }
        _check_manifest(manifest, manifest_sha256)
        tuning.to_csv(output / "tuning.csv", index=False)
        (output / "reference.json").write_text(
            json.dumps(reference, indent=2) + "\n", encoding="utf-8"
        )

    return reference


def evaluate_test(run_dir: str | Path, *, output_dir: str | Path | None = None) -> Path:
    """Evaluate all frozen reference settings on test without a new parameter search."""
    run_dir = Path(run_dir)
    reference = json.loads((run_dir / "reference.json").read_text(encoding="utf-8"))
    if reference["class_order"] != list(CLASS_ORDER):
        raise ValueError("Reference class order differs from current CLASS_ORDER")

    destination = Path(output_dir) if output_dir is not None else run_dir / "test"
    paths = reference["paths"]
    manifest = Path(paths["splits_path"])
    with _new_output_directory(destination) as output:
        _check_manifest(manifest, reference["manifest_sha256"])
        train = load_feature_split("train", **paths)
        if _training_fingerprint(train) != reference["train_sha256"]:
            raise ValueError("Training inputs changed since model selection. Run baseline selection again.")

        test = load_feature_split("test", **paths)
        _check_block_dimensions("test", test, reference["block_dimensions"])
        models = _fit_reference_models(train, reference["model_settings"], reference["seed"])
        _write_scores(output, models, {"test": test})
        _check_manifest(manifest, reference["manifest_sha256"])

    return destination


def _select_settings(
    train: FeatureSplit, validation: FeatureSplit, seed: int
) -> tuple[dict[str, dict], pd.DataFrame]:
    settings = {}
    candidates = []
    for name in MODEL_NAMES:
        rows = []
        for params in ParameterGrid(MODEL_PARAMETER_GRIDS[name]):
            model = make_model(name, params, seed=seed)
            model.fit(train.X, train.y, groups=train.item_ids)
            score = f1_score(
                validation.y,
                model.predict(validation.X),
                labels=range(len(CLASS_ORDER)),
                average="macro",
                zero_division=0,
            )
            rows.append({"model": name, "params": params, "validation_macro_f1": score})

        best = max(rows, key=lambda row: row["validation_macro_f1"])
        settings[name] = best["params"]
        candidates.extend(
            dict(row, params=json.dumps(row["params"], sort_keys=True), selected=row is best)
            for row in rows
        )
    return settings, pd.DataFrame(candidates)


def _fit_reference_models(
    train: FeatureSplit, settings: Mapping[str, Mapping[str, object]], seed: int
) -> dict[str, Classifier]:
    ensemble = make_ensemble(settings, seed=seed).fit(train.X, train.y, groups=train.item_ids)
    return {**ensemble.models_, ENSEMBLE_NAME: ensemble}


def _write_scores(
    output: Path, models: Mapping[str, Classifier], splits: Mapping[str, FeatureSplit]
) -> pd.DataFrame:
    rows = []
    predictions = []
    for split, data in splits.items():
        for name, model in models.items():
            probabilities = model.predict_proba(data.X)
            rows.extend(metric_rows(split, name, data.y, probabilities))
            predictions.append(prediction_frame(split, name, data.sample_ids, data.y, probabilities))

    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    return metrics


def _check_block_dimensions(
    split: str, data: FeatureSplit, expected: Mapping[str, int]
) -> None:
    if data.block_dimensions != expected:
        raise ValueError(f"{split} block dimensions {data.block_dimensions} differ from train {expected}")


def _check_manifest(path: Path, expected_sha256: str) -> None:
    if sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("Split manifest changed since model selection. Run baseline selection again.")


def _training_fingerprint(train: FeatureSplit) -> str:
    """Hash aligned training inputs so a test run can reproduce the selected fits."""
    metadata = {
        "sample_ids": train.sample_ids.tolist(),
        "item_ids": train.item_ids.tolist(),
        "labels": train.y.tolist(),
        "dimensions": train.block_dimensions,
        "dtype": train.X.dtype.str,
    }
    digest = sha256(json.dumps(metadata, sort_keys=True).encode("utf-8"))
    digest.update(memoryview(np.ascontiguousarray(train.X)).cast("B"))
    return digest.hexdigest()


@contextmanager
def _new_output_directory(destination: Path) -> Iterator[Path]:
    """Publish the files together once a run succeeds."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
        staging = Path(temp) / "result"
        staging.mkdir()
        yield staging
        staging.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Select models on validation")
    train.add_argument("--dataset", type=Path, default=DATA_DIR / "dataset.parquet")
    train.add_argument("--splits", type=Path, default=DATA_DIR / "splits.csv")
    train.add_argument("--features", type=Path, default=Path("artifacts"))
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--seed", type=int, default=SEED)

    test = commands.add_parser("test", help="Evaluate frozen reference models on test")
    test.add_argument("--run", type=Path, required=True)
    test.add_argument("--output", type=Path, help="Defaults to the test folder under --run")

    args = parser.parse_args()
    try:
        if args.command == "train":
            reference = run_baseline(
                dataset_path=args.dataset,
                splits_path=args.splits,
                features_dir=args.features,
                output_dir=args.output,
                seed=args.seed,
            )
            print(f"Selected {reference['best_model']} on validation. Results in {args.output}")
        else:
            destination = evaluate_test(args.run, output_dir=args.output)
            print(f"Frozen test results in {destination}")
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
