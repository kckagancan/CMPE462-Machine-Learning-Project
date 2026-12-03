"""End-to-end checks for the Part 2 baseline using synthetic input files."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from common import CLASS_ORDER, SEED, save_feature_block
from role_c.evaluation.baseline import evaluate_test, run_baseline
from role_c.evaluation.features import load_feature_split
from role_c.examples.synthetic_baseline import BLOCK_DIMENSIONS, write_synthetic_inputs
from role_c.models import MODEL_NAMES


class BaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory(prefix="cmpe462-baseline-test-")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.inputs = write_synthetic_inputs(self.directory)
        self.input_paths = {
            "dataset_path": self.inputs.dataset_path,
            "splits_path": self.inputs.splits_path,
            "features_dir": self.inputs.features_dir,
        }
        self.output = self.directory / "reference"

    def test_feature_blocks_align_to_manifest(self) -> None:
        loaded = load_feature_split("train", **self.input_paths)
        manifest = self.inputs.manifest
        ordered_ids = manifest.loc[manifest["split"] == "train", "sample_id"].to_numpy()
        with np.load(self.inputs.features_dir / "audio_train.npz", allow_pickle=False) as block:
            self.assertFalse(np.array_equal(block["sample_ids"], ordered_ids))
        np.testing.assert_array_equal(loaded.sample_ids, ordered_ids)
        np.testing.assert_array_equal(loaded.X, self.inputs.feature_rows.loc[ordered_ids].to_numpy())
        self.assertEqual(list(loaded.block_dimensions.items()), list(BLOCK_DIMENSIONS.items()))

    def test_reference_selection_and_final_test_are_separate(self) -> None:
        self.assertEqual(list(self.inputs.features_dir.glob("*_test.npz")), [])
        reference = run_baseline(**self.input_paths, output_dir=self.output)
        reference_file = self.output / "reference.json"
        saved_reference = reference_file.read_bytes()
        self.assertEqual(reference["best_model"], json.loads(saved_reference)["best_model"])
        self.assertEqual(reference["seed"], SEED)
        self.assertEqual(reference["block_dimensions"], BLOCK_DIMENSIONS)

        tuning = pd.read_csv(self.output / "tuning.csv")
        self.assertEqual(len(tuning), 12)
        self.assertEqual(set(tuning["model"]), set(MODEL_NAMES))
        self.assertGreater(tuning.groupby("model")["validation_macro_f1"].nunique().max(), 1)
        selected = tuning.loc[tuning["selected"]].set_index("model")
        self.assertEqual(len(selected), len(MODEL_NAMES))
        pd.testing.assert_series_equal(
            selected["validation_macro_f1"].sort_index(),
            tuning.groupby("model")["validation_macro_f1"].max(),
        )
        for name in MODEL_NAMES:
            self.assertEqual(reference["model_settings"][name], json.loads(selected.loc[name, "params"]))
        self.assertIn(reference["best_single_model"], MODEL_NAMES)

        metrics = pd.read_csv(self.output / "metrics.csv")
        self.assertEqual(set(metrics["split"]), {"train", "val"})
        self.assertEqual(len(metrics), 2 * (len(MODEL_NAMES) + 1) * (len(CLASS_ORDER) + 1))
        validation = metrics.loc[(metrics["split"] == "val") & (metrics["scope"] == "overall")]
        scores = validation.set_index("model")["f1"]
        self.assertGreater(scores.min(), 0.65)
        self.assertEqual(scores[reference["best_model"]], scores.max())
        self.assertEqual(scores[reference["best_single_model"]], scores[list(MODEL_NAMES)].max())

        predictions = pd.read_csv(self.output / "predictions.csv")
        self.assert_predictions_match_manifest(predictions, {"train", "val"})

        self.inputs.write_feature_split("test", seed=SEED + 2)
        test_output = evaluate_test(self.output)
        test_metrics = pd.read_csv(test_output / "metrics.csv")
        self.assertEqual(set(test_metrics["split"]), {"test"})
        self.assertEqual(len(test_metrics), (len(MODEL_NAMES) + 1) * (len(CLASS_ORDER) + 1))
        self.assert_predictions_match_manifest(pd.read_csv(test_output / "predictions.csv"), {"test"})
        self.assertEqual(reference_file.read_bytes(), saved_reference)
        self.assertFalse((test_output / "tuning.csv").exists())

    def assert_predictions_match_manifest(self, predictions: pd.DataFrame, splits: set[str]) -> None:
        probability_columns = [f"prob_{label}" for label in CLASS_ORDER]
        self.assertEqual(list(predictions.columns[-len(CLASS_ORDER) :]), probability_columns)
        self.assertEqual(set(predictions["split"]), splits)
        labels = pd.read_parquet(self.inputs.dataset_path).set_index("sample_id")["label"]
        for split in splits:
            manifest = self.inputs.manifest
            expected_ids = manifest.loc[manifest["split"] == split, "sample_id"].to_numpy()
            for model in (*MODEL_NAMES, "soft_voting"):
                rows = predictions.loc[(predictions["split"] == split) & (predictions["model"] == model)]
                np.testing.assert_array_equal(rows["sample_id"], expected_ids)
                np.testing.assert_array_equal(rows["true_label"], labels.loc[expected_ids].to_numpy())
                probabilities = rows[probability_columns].to_numpy()
                np.testing.assert_allclose(probabilities.sum(axis=1), 1)
                np.testing.assert_array_equal(
                    rows["predicted_label"], np.asarray(CLASS_ORDER)[probabilities.argmax(axis=1)]
                )

    def test_reference_is_reproducible_for_the_same_seed(self) -> None:
        first = run_baseline(**self.input_paths, output_dir=self.output)
        repeated_output = self.directory / "repeat"
        repeated = run_baseline(**self.input_paths, output_dir=repeated_output)
        for key in ("best_model", "best_single_model", "model_settings", "validation"):
            self.assertEqual(first[key], repeated[key])
        for filename in ("tuning.csv", "metrics.csv", "predictions.csv"):
            self.assertEqual((self.output / filename).read_bytes(), (repeated_output / filename).read_bytes())

    def test_reference_rejects_changed_block_dimensions_with_same_total(self) -> None:
        image_path = self.inputs.features_dir / "image_val.npz"
        audio_path = self.inputs.features_dir / "audio_val.npz"
        with np.load(image_path, allow_pickle=False) as block:
            image_ids, image = block["sample_ids"], block["X"]
        with np.load(audio_path, allow_pickle=False) as block:
            audio_ids, audio = block["sample_ids"], block["X"]
        save_feature_block(image_path, image_ids, np.column_stack((image, image[:, 0])))
        save_feature_block(audio_path, audio_ids, audio[:, :-1])

        with self.assertRaisesRegex(ValueError, "val block dimensions"):
            run_baseline(**self.input_paths, output_dir=self.output)
        self.assertFalse(self.output.exists())

    def test_final_test_rejects_changed_manifest_or_training_features(self) -> None:
        run_baseline(**self.input_paths, output_dir=self.output)
        self.inputs.write_feature_split("test", seed=SEED + 2)

        original_manifest = self.inputs.splits_path.read_bytes()
        changed_manifest = self.inputs.manifest.copy()
        changed_manifest["split"] = changed_manifest["split"].replace({"val": "test", "test": "val"})
        changed_manifest.to_csv(self.inputs.splits_path, index=False)
        with self.assertRaisesRegex(ValueError, "Split manifest changed"):
            evaluate_test(self.output)
        self.inputs.splits_path.write_bytes(original_manifest)

        training_block = self.inputs.features_dir / "image_train.npz"
        with np.load(training_block, allow_pickle=False) as block:
            sample_ids, features = block["sample_ids"], block["X"]
        features[0, 0] += 1
        save_feature_block(training_block, sample_ids, features)
        with self.assertRaisesRegex(ValueError, "Training inputs changed"):
            evaluate_test(self.output)
        self.assertFalse((self.output / "test").exists())


if __name__ == "__main__":
    unittest.main()
