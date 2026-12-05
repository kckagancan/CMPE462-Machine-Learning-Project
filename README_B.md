# Role B experiments

Role B builds the audio, text, and attribute feature blocks. It also runs the Task 2 experiments on dimensionality reduction (Q1), clustering (Q2), cluster comparison across modalities (Q3), and learning with few labels (Q6).

Use Python 3.11 and run every command from the repository root. B imports `common.py` and the role C models and evaluation helpers, so install both requirement files.

```sh
python -m pip install -r requirements-b.txt -r role_c/requirements.txt
```

Every step uses seed `462` from `common.py`. Learned steps (TF-IDF, SVD, scalers, PCA, cluster models, label spreading) are fitted on the training split only, and test is used only by the final commands at the end.


## Feature blocks (Task 1 Q1(c))

```sh
python b_features.py extract --output artifacts
```

This writes `audio_`, `text_`, and `attributes_{train,val,test}.npz` next to role A's `image_*.npz`. Each file holds `sample_ids` and `X`.

| Block | Width | Procedure | Fitted on train? |
| --- | --- | --- | --- |
| `audio` | 75 | Mono 16 kHz audio with pre-emphasis. 25 ms Hamming frames with a 10 ms hop, a 512-point FFT, 40 mel filters, a log, and a DCT to 20 MFCCs. The block holds the MFCC mean and standard deviation over frames (40), the mean absolute delta (20), the mean and standard deviation of six spectral statistics (12), and duration, log crest factor, and time to peak (3). | No |
| `text` | 48 | TF-IDF on 1- and 2-grams (lowercase, English stop words, `min_df=2`, sublinear term frequency), then TruncatedSVD to 48 components and L2 normalization. | Yes |
| `attributes` | 22 | `log1p` of length, weight, and price (3), plus one-hot color (14 values from the schema) and one-hot material (5). | No |

With role A's 168 image features, the fused vector has 313 dimensions, in the order image, audio, text, attributes. `b_features.load_fused(split)` returns that vector with its metadata columns.

The SVD width was compared on validation. With 48 components the fused SVM reaches its best validation macro F1 (0.984). Larger widths stay within 0.005 of that and add dimensions, so 48 was kept.

```sh
python b_features.py text-sweep --output artifacts/b-text-sweep
```

The PCA comparison reads role C's reference run, so run it once the blocks exist.

```sh
python -m role_c.evaluation.baseline train --output artifacts/c-reference
```

## Task 2 Q1: PCA and intrinsic dimensionality

```sh
python b_pca.py analyze --output artifacts/b-pca
python b_pca.py compare --output artifacts/b-pca
```

`analyze` standardizes the features on train and fits a full PCA, both for each block and for the fused vector. It writes the following files:

- `intrinsic_dimension.csv`: components for 80, 90, 95, and 99 % of the variance, the participation ratio, and the Levina–Bickel MLE estimate with 10 and 20 neighbours.
- `cumulative_variance.png` and `pc1_pc2.png`.
- `fused_block_composition.csv`: how much of each block's variance the fused PCs keep.

`compare` repeats the Task 1 Q2(a) model selection on PCA features. It uses role C's grids and selection by validation macro F1. It tries d ∈ {5, 10, 20, 40, 80} and the dimensions for 90, 95, and 99 % of the variance. The chosen d is the smallest one within 0.005 of the best validation macro F1, and it is saved in `pca_reference.json` (d = 122). The command also writes `pca_metrics.csv`, `pca_tuning.csv`, and `val_f1_by_dimension.png`.

## Task 2 Q2: clustering the fused features

```sh
python b_clusters.py fused --no-pca --output artifacts/b-clusters-no-pca
python b_clusters.py fused --output artifacts/b-clusters
```

The first command is the main result. It clusters the standardized features directly with k-means++ (20 restarts), a diagonal Gaussian mixture, and Ward agglomerative clustering. Each runs on two weightings: "standard" (unit-variance features) and "balanced" (each block divided by the square root of its width). K runs from 2 to 15 and is chosen by silhouette (BIC for the mixture); K = 5 is also run for a direct comparison with the classes. The command writes:

- `k_selection.csv`: silhouette, Calinski–Harabasz, and Davies–Bouldin scores for every K.
- `external_metrics.csv`: ARI, NMI, homogeneity, completeness, V-measure, purity, and the Hungarian-matched accuracy against label, material, color, provenance, team, and generator, on train and on validation samples assigned to the fitted clusters.
- `chosen_k.json`, the plots, and contingency tables under `contingency/`.

The second command repeats the analysis after a 90 % PCA as a robustness check.

## Task 2 Q3: clusters across modalities

```sh
python b_clusters.py modalities --output artifacts/b-clusters-modalities
```

This runs k-means on each block separately and on the balanced fused vector, at K = 5 and at the K with the highest silhouette. It writes the following files:

- `modality_agreement.csv`: pairwise ARI and NMI between the views.
- `modality_targets.csv`: what each view's clusters follow, plus item consistency.
- `modality_k_selection.csv`, `modality_chosen_k.json`, and three heatmaps.

The fake-pair part of Q3 belongs to role A.

## Task 2 Q6: k labels per class

```sh
python b_few_labels.py --output artifacts/b-few-labels
```

For k ∈ {1, 2, 3, 5, 10, 20, 50}, the script draws k labelled samples per class from k different items. It does this 10 times per k. The rest of the training split is used without labels. It compares four methods: softmax on the labelled samples only, softmax on a PCA fitted to all training samples, label spreading (50-NN graph on the balanced features), and class-balanced self-training. All hyperparameters are fixed in the script.

The command writes `runs.csv`, `curve.csv` (mean and standard deviation), `details.csv` (pseudo-label quality), `settings.json`, and `accuracy_vs_k.png` under `artifacts/b-few-labels/val/`. The plot's reference line is the Task 1 accuracy read from `artifacts/c-reference`. A first run with textbook settings is kept as `val-v1-apriori/`. `notes_b.md` explains why two settings changed after it.

## Final test runs

Run these commands once, after every setting above is frozen. Role C's test run provides the Task 1 reference line for the Q6 test plot.

```sh
python -m role_c.evaluation.baseline test --run artifacts/c-reference
python b_pca.py test --run artifacts/b-pca
python b_few_labels.py --split test --output artifacts/b-few-labels
```

`b_pca.py test` refits the scaler, the PCA, and the saved model settings on train, then writes `artifacts/b-pca/test/`. It refuses to overwrite an existing test directory. The clustering experiments use only train and validation.

## Outputs at a glance

| Question | Command | Output directory |
| --- | --- | --- |
| Task 1 Q1(c) features | `b_features.py extract` | `artifacts/{audio,text,attributes}_*.npz` |
| SVD width check | `b_features.py text-sweep` | `artifacts/b-text-sweep/` |
| Task 2 Q1 | `b_pca.py analyze`, `compare`, `test` | `artifacts/b-pca/` |
| Task 2 Q2 | `b_clusters.py fused --no-pca` (main), `fused` (PCA check) | `artifacts/b-clusters-no-pca/`, `artifacts/b-clusters/` |
| Task 2 Q3 (clusters) | `b_clusters.py modalities` | `artifacts/b-clusters-modalities/` |
| Task 2 Q6 | `b_few_labels.py` | `artifacts/b-few-labels/{val,test}/` |

On macOS, NumPy's Accelerate backend can print spurious "divide by zero" or "overflow" warnings from matrix products. The results match a reference `einsum` computation, so `python -W ignore` can hide them.
