# Role C models and baseline evaluation

Part 1 provides three classifiers and an equal-weight soft-voting ensemble. C can use them for supervised experiments, and B can use the same constructors with PCA features.

## Run the example and tests

Use the project’s Python 3.11 environment and run these commands from the repository root.

```sh
python -m pip install -r role_c/requirements.txt
python -m role_c.examples.synthetic_models
python -W error -m unittest discover -s role_c/tests -v
```

The example creates 150 training rows and 60 validation rows with 12 features across the five project classes. It keeps each synthetic item in a single split and uses `common.SEED` to reproduce the data.

## Build and fit a model

```python
from role_c.models import make_ensemble, make_model

settings = {"softmax": {"l2": 0.01}, "rbf_svm": {"C": 1.0, "gamma": "scale"}}
model = make_model("rbf_svm", settings["rbf_svm"])
model.fit(X_train, y_train, groups=train_item_ids)
probabilities = model.predict_proba(X_val)

ensemble = make_ensemble(settings)
ensemble.fit(X_train, y_train, groups=train_item_ids)
predictions = ensemble.predict(X_val)
```

Use a finite numeric feature matrix and integer labels from `common.CLASS_TO_INDEX`. `fit(X, y)` also works without group IDs. Pass `groups=` in training row order when a physical item has multiple rows. The SVM uses the IDs to build item-disjoint calibration folds. The other classifiers fit the provided rows directly.

`predict_proba(X)` returns one column per class in `common.CLASS_ORDER`. A class absent from training gets a zero column. At least two classes are needed for all models. SVM calibration also needs enough independent training examples per observed class to make valid folds. When item IDs are available, this means at least two distinct items per class with all observed classes represented in each fold. The ensemble uses the same requirement because it includes the SVM.

## Starting settings

| Model | Default settings and training |
| --- | --- |
| `softmax` | NumPy multinomial cross-entropy plus L2 regularization (`l2=0.01`). Uses zero initialization, train-fitted standardization, a maximum gradient step of `1.0`, up to 500 iterations, and gradient tolerance `1e-6`. `coef_` is in standardized units and follows `observed_classes_`. |
| `rbf_svm` | RBF kernel with `C=1.0`, `gamma="scale"`, and seed `462`. Fits scaling inside each calibration fold. Sigmoid calibration uses out-of-fold training predictions, then the base SVM is fitted on all supplied training rows. |
| `gaussian_nb` | Gaussian likelihoods per class and feature with `var_smoothing=1e-9`. |
| Soft-voting ensemble | Fits fresh instances of the three configured classifiers and averages their aligned probabilities equally. |

## Run reference training and evaluation

To try the full flow on artificial data, run `python -m role_c.examples.synthetic_baseline`. It generates a Parquet dataset, a split manifest and shuffled feature blocks in a temporary directory.

For the course dataset, put the four feature files for each split under `artifacts/`. The runner expects `image_<split>.npz`, `audio_<split>.npz`, `text_<split>.npz` and `attributes_<split>.npz`, each with `sample_ids` and `X`. It joins them in that order and records their widths. Use `--dataset`, `--splits` and `--features` to override the shared local paths.

```sh
python -m role_c.evaluation.baseline train --output artifacts/c-reference
```

This command fits 12 candidates on train, chooses each model’s settings by validation macro F1 and evaluates the selected models and ensemble. Tied candidates retain grid order. Tied models retain the shared model order, with the ensemble last. It writes four files into the new output directory.

| File | Contents |
| --- | --- |
| `tuning.csv` | Each candidate’s settings, validation macro F1 and selection flag. |
| `reference.json` | Selected settings, best model and best single model, validation accuracy and macro F1, seed, input paths, feature widths and fingerprints. |
| `metrics.csv` | Train and validation metrics overall and by class for all four models. Overall precision, recall and F1 are macro averages. Per-class accuracy uses one-vs-rest labels. Macro AUC averages the evaluable one-vs-rest classes, with undefined AUC entries left blank. |
| `predictions.csv` | Each prediction keyed by `sample_id`, with its split, model, label and five probability columns. |

After the reference settings are frozen, run final evaluation with the test feature files available.

```sh
python -m role_c.evaluation.baseline test --run artifacts/c-reference
```

The test command checks that the manifest and aligned training inputs match the reference. It refits the saved settings and writes test metrics and predictions under `artifacts/c-reference/test/`. For a replay, choose a fresh output path with `--output`.
