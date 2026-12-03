"""Part 2 metric definitions and prediction exports."""

import unittest

import numpy as np

from common import CLASS_ORDER
from role_c.evaluation.metrics import metric_rows, prediction_frame


class MetricTests(unittest.TestCase):
    def setUp(self) -> None:
        self.labels = np.array([0, 0, 2, 2])
        self.probabilities = np.array(
            [
                [0.70, 0.10, 0.10, 0.050, 0.050],
                [0.40, 0.05, 0.50, 0.025, 0.025],
                [0.10, 0.05, 0.75, 0.050, 0.050],
                [0.05, 0.05, 0.85, 0.025, 0.025],
            ]
        )

    def test_macro_metrics_use_all_classes_and_exclude_undefined_auc(self) -> None:
        overall, *classes = metric_rows("val", "softmax", self.labels, self.probabilities)
        self.assertEqual([row["class_name"] for row in classes], list(CLASS_ORDER))
        self.assertEqual(overall["accuracy"], 0.75)
        self.assertAlmostEqual(overall["f1"], (2 / 3 + 0.8) / len(CLASS_ORDER))
        self.assertEqual(overall["auc"], 1.0)
        self.assertEqual(classes[0]["support"], 2)
        self.assertEqual(classes[0]["accuracy"], 0.75)
        self.assertEqual(classes[0]["recall"], 0.5)
        self.assertIsNone(classes[1]["auc"])
        self.assertEqual(classes[1]["f1"], 0.0)

    def test_prediction_export_keeps_ids_and_class_order(self) -> None:
        sample_ids = np.array(["s3", "s1", "s4", "s2"])
        frame = prediction_frame("val", "softmax", sample_ids, self.labels, self.probabilities)
        self.assertEqual(frame["sample_id"].tolist(), sample_ids.tolist())
        self.assertEqual(frame["true_label"].tolist(), ["pencil", "pencil", "eraser", "eraser"])
        self.assertEqual(frame["predicted_label"].tolist(), ["pencil", "eraser", "eraser", "eraser"])
        self.assertEqual(frame.columns[-len(CLASS_ORDER) :].tolist(), [f"prob_{c}" for c in CLASS_ORDER])
        np.testing.assert_allclose(frame[[f"prob_{c}" for c in CLASS_ORDER]], self.probabilities)

    def test_rejects_invalid_probabilities_and_prediction_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "sum to one"):
            metric_rows("val", "softmax", self.labels, self.probabilities * 0.5)
        with self.assertRaisesRegex(ValueError, "one ID per prediction"):
            prediction_frame("val", "softmax", np.array(["s1"]), self.labels, self.probabilities)
