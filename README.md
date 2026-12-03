# CMPE462 Machine Learning Project

Backpack Inventory is a multimodal classification project using images, audio, text, and item attributes.

## Setup

Use Python 3.11 and install the shared dependencies.

```sh
python -m pip install -r requirements.txt
```

Keep the course Parquet and split manifest locally under `data/`.

```text
data/
  dataset.parquet
  splits.csv
```

`splits.csv` is the local format expected by `common.py`, with columns `sample_id,split` and split names `train`, `val`, and `test`. Use the official assignments and normalize their file format or split names if needed. Preserve each sample's assigned split. For a T15 development run, pass separate paths for the T15 Parquet and a manifest grouped by physical item.

```python
from common import CLASS_TO_INDEX, load_split

train = load_split("train", columns=["item_id", "label", "text"])
y_train = train["label"].map(CLASS_TO_INDEX).to_numpy()
```

`load_split` keeps manifest row order and always includes `sample_id`. Select only the columns needed for the current step. Read media columns when extracting their features.

## Shared interfaces

- Use seed `462` and the class order defined in `common.py`. The primary model selection metric is validation macro F1.
- Store feature blocks under `artifacts/`, for example `artifacts/image_train.npz`. `save_feature_block` writes `sample_ids` and `X`. `load_feature_block` aligns rows to the split by `sample_id` and verifies the IDs match. Keep feature block names and dimensions in each experiment's configuration.
- Fuse blocks in this order: image, audio, text, attributes. Aim for a combined dimension between 11 and 499, inclusive. Use image, audio, text, length, weight, color, material, and price to build model inputs. Use `sample_id`, `item_id`, `team_id`, `provenance`, and `generator` for joins and analysis.
- Models provide `fit(X, y)`, `predict(X)` and `predict_proba(X)`. Use integer labels from `CLASS_TO_INDEX`. `predict_proba` returns one column per class in `CLASS_ORDER`. The PCA experiment uses the same classifier interface.
- Fit learned preprocessing on the training samples selected for that experiment. Use the fitted transforms on validation and test. Use test results for final evaluation.

## Working on main

Pull updates before starting. Commit focused changes in the files for your role and push them with your own GitHub-associated commit email. Coordinate edits to `common.py` and shared dependencies before changing either file.

- A owns data loading and image features.
- B owns audio, text, attribute features, and fusion.
- C owns models and supervised evaluation.

The course dataset and extracted features stay local during development. The course submission packages code, extracted features, and reproduction instructions together.
