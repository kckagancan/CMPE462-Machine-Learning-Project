# Role A experiments

Install `requirements-a.txt` in the project environment. Keep datasets, split manifests, images, and feature outputs local.

## T15 development run

Use the T15 Parquet to develop and check the pipeline. Create the development manifest once. It assigns 6 train, 2 validation, and 2 test items in each class with seed 462. All views and augmentations of each item stay together.

```sh
python a_data.py --dataset ../submission/dataset.parquet dev-splits --output data/t15-dev-splits.csv
python a_data.py --dataset ../submission/dataset.parquet --splits data/t15-dev-splits.csv describe --output artifacts/t15-dev/overview
python a_data.py --dataset ../submission/dataset.parquet --splits data/t15-dev-splits.csv extract --output artifacts/t15-dev
python a_analysis.py --dataset ../submission/dataset.parquet --splits data/t15-dev-splits.csv --features artifacts/t15-dev --output artifacts/t15-dev/analysis --corrupt-test
```

## Official run

Keep the 16 official Parquet shards together under `data/dataset.parquet`, which can also be a link to the downloaded shard directory. Keep a copy of the original manifest. For the loader's `data/splits.csv`, rename the official `validation` split to `val` and preserve all sample assignments. Both paths are ignored by Git.

```sh
python a_data.py describe --output artifacts/overview
python a_data.py extract --output artifacts
python a_analysis.py --features artifacts --output artifacts/analysis --corrupt-test
```

Use `--corrupt-test` for the final Q4 evaluation after choosing the procedure on train and validation.

## Task 1 Q1

- **Dataset description.** `describe` produces counts by class, team, and class within team. It also saves one real training image per class with the corresponding item attributes in `class_examples.csv`.
- **T15 collection.** Each of the 50 items contributed five photos and five drop recordings, paired by file number. One description and attribute record were reused across each item's samples. Photos were oriented and encoded as RGB JPEGs. Recordings were trimmed around the impact and stored as mono 16 kHz PCM16 WAV. Each real sample produced a light and a moderate augmentation. Images received geometric and photometric perturbations. Recordings received shifts, gain changes, and noise. Augmented samples retain the source `item_id`, label, description, and attributes. Refer to the T15 data card for approximate measurements and other limitations.
- **Image features.** Resize each image with its aspect ratio preserved, then pad the grayscale version to 72 by 72 pixels for HOG. Accumulate magnitude-weighted unsigned gradients in nine orientation bins per cell. Normalize overlapping 2-by-2 cell blocks with L2-Hys normalization. The four blocks yield 144 shape features. Add 8 normalized bins per RGB channel from the unpadded image for 24 color features. Each row has 168 features. The extractor learns no statistics across samples and saves rows keyed by `sample_id` in `image_{train,val,test}.npz`.
- **Similarity and outliers.** `class_cosine_similarity.csv` reports the mean cosine similarity over validation–training pairs by class. Compare the diagonal with off-diagonal entries to identify class overlap. `same_class_team_similarity.csv` repeats the comparison by team within each class. `validation_outliers.csv` ranks images by distance to their nearest training class centroid. The threshold is the 95th percentile of validation distances.

## Task 2 Q3 fake pairs

This experiment needs `audio_train.npz` and `audio_val.npz` from Role B in the same feature directory as the image blocks. Each block must have one vector per sample in the corresponding split. Identify the team and generator labels that are documented to produce both a synthetic image and synthetic audio. One example for the two T15 profiles follows.

```sh
python a_fake_pairs.py --dataset ../submission/dataset.parquet --splits data/t15-dev-splits.csv \
  --features artifacts/t15-dev --output artifacts/t15-dev/fake-pairs \
  --fake-source T15:pillow_light_v3+wav_light_v3 \
  --fake-source T15:pillow_moderate_v3+wav_moderate_v3
```

The detector fits Isolation Forest to real training pairs and calibrates its threshold on separate real training items. It evaluates image only, audio only, and concatenated image and audio on the same validation pairs. The metrics file reports balanced accuracy, fake recall, false alarm rate, and AUROC. Provenance and generator identify evaluation examples.

## Task 2 Q4 corrupted test samples

The comparison includes the Task 1 centroid baseline, an Isolation Forest fit on training image features, and a pixel-noise score based on the median absolute deviation of diagonal differences in 2-by-2 grayscale tiles. Set each threshold at the 95th percentile of its scores on unmodified validation data. Select 25 percent of the test rows, rounded down, with seed 462. Add zero-mean Gaussian noise with a standard deviation of 45 on the 0–255 RGB scale and score the resulting images. `corrupted_test_summary.csv` reports detected corruptions and how many unmodified test rows each method also flags. The pixel score targets this noise experiment specifically.
