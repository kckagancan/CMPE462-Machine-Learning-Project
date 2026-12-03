"""Part 1 model contract checks using synthetic data only."""

import unittest

import numpy as np

from common import CLASS_ORDER, SEED
from role_c.examples.synthetic_models import make_synthetic_split
from role_c.models import MODEL_NAMES, make_ensemble, make_model


class ModelContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = make_synthetic_split()

    def fit(self, model):
        data = self.data
        return model.fit(data.X_train, data.y_train, groups=data.train_groups)

    def test_predictions_follow_shared_probability_contract(self):
        models = {name: make_model(name) for name in MODEL_NAMES}
        models["soft_voting"] = make_ensemble()
        for name, model in models.items():
            with self.subTest(model=name):
                self.assertIs(self.fit(model), model)
                probabilities = model.predict_proba(self.data.X_val)
                predictions = model.predict(self.data.X_val)
                self.assertEqual(probabilities.shape, (len(self.data.y_val), len(CLASS_ORDER)))
                self.assertTrue(np.isfinite(probabilities).all())
                self.assertTrue(((0 <= probabilities) & (probabilities <= 1)).all())
                np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
                self.assertTrue(np.issubdtype(predictions.dtype, np.integer))
                np.testing.assert_array_equal(predictions, probabilities.argmax(axis=1))
                self.assertGreater(np.mean(predictions == self.data.y_val), 0.85)

    def test_absent_labels_keep_their_canonical_columns(self):
        data = self.data
        observed_classes = np.array([0, 2, 4])
        selected = np.isin(data.y_train, observed_classes)
        models = {name: make_model(name) for name in MODEL_NAMES}
        models["soft_voting"] = make_ensemble()
        for name, model in models.items():
            with self.subTest(model=name):
                model.fit(data.X_train[selected], data.y_train[selected])
                probabilities = model.predict_proba(data.X_val)
                self.assertEqual(probabilities.shape[1], len(CLASS_ORDER))
                np.testing.assert_array_equal(probabilities[:, [1, 3]], 0.0)
                np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
                self.assertTrue(np.isin(model.predict(data.X_val), observed_classes).all())

    def test_soft_voting_is_the_equal_probability_average(self):
        ensemble = self.fit(make_ensemble())
        self.assertEqual(tuple(ensemble.models_), tuple(MODEL_NAMES))
        member_probabilities = [
            model.predict_proba(self.data.X_val) for model in ensemble.models_.values()
        ]
        np.testing.assert_allclose(
            ensemble.predict_proba(self.data.X_val), np.mean(member_probabilities, axis=0)
        )

    def test_fresh_fit_and_refit_are_reproducible(self):
        first = self.fit(make_ensemble(seed=SEED))
        expected = first.predict_proba(self.data.X_val)
        fresh = self.fit(make_ensemble(seed=SEED))
        np.testing.assert_allclose(fresh.predict_proba(self.data.X_val), expected)
        self.fit(first)
        np.testing.assert_allclose(first.predict_proba(self.data.X_val), expected)

    def test_grouped_calibration_keeps_items_within_folds(self):
        data = self.data
        model = self.fit(make_model("rbf_svm"))
        calibration_rows = []
        for training, calibration in model.estimator_.cv:
            shared_groups = np.intersect1d(data.train_groups[training], data.train_groups[calibration])
            self.assertEqual(shared_groups.size, 0)
            np.testing.assert_array_equal(
                np.unique(data.y_train[calibration]), np.arange(len(CLASS_ORDER))
            )
            calibration_rows.extend(calibration)
        np.testing.assert_array_equal(sorted(calibration_rows), np.arange(len(data.y_train)))

    def test_grouped_calibration_requires_independent_groups(self):
        model = make_model("rbf_svm")
        data = self.data
        with self.assertRaises(ValueError):
            model.fit(data.X_train, data.y_train, groups=data.y_train)

    def test_failed_member_refit_preserves_ensemble_predictions(self):
        data = self.data
        ensemble = self.fit(make_ensemble())
        expected = ensemble.predict_proba(data.X_val)
        with self.assertRaises(ValueError):
            ensemble.fit(data.X_train, data.y_train, groups=data.y_train)
        np.testing.assert_allclose(ensemble.predict_proba(data.X_val), expected)

    def test_gaussian_nb_uses_class_priors_when_all_features_are_constant(self):
        X = np.ones((6, 12))
        y = np.array([0, 0, 0, 0, 4, 4])
        model = make_model("gaussian_nb").fit(X, y)
        expected = np.array([[2 / 3, 0, 0, 0, 1 / 3]])
        np.testing.assert_allclose(model.predict_proba(X[:1]), expected)

    def test_invalid_inputs_and_unfitted_prediction_are_rejected(self):
        model = make_model("softmax")
        with self.assertRaises((ValueError, RuntimeError)):
            model.predict(self.data.X_val)

        X, y = self.data.X_train, self.data.y_train
        invalid_features = X.copy()
        invalid_features[0, 0] = np.nan
        invalid_labels = y.copy()
        invalid_labels[0] = len(CLASS_ORDER)
        for bad_X, bad_y in [(invalid_features, y), (X, invalid_labels), (X, y[:-1])]:
            with self.assertRaises(ValueError):
                model.fit(bad_X, bad_y)

        self.fit(model)
        with self.assertRaises(ValueError):
            model.predict(self.data.X_val[:, :-1])


if __name__ == "__main__":
    unittest.main()
