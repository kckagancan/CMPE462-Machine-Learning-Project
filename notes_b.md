# Role B notes — what we did and why

Working notes for the report and the oral exam. Updated after every stage.

---

## Stage 1 — Data and features

### 1.1 Data preparation

- Source: Hugging Face `cmpe462-fall2026/shared` → `data/official/` (16 Parquet shards + `splits.csv`). 11,797 samples, 820 items, 15 groups (G01–G15). About 3,839 real and 7,958 synthetic samples.
- `data/dataset.parquet` is a symlink to `official/data`. `data/splits.csv` holds the `sample_id,split` columns of the official manifest with `validation` renamed to `val` (the shared loader expects `val`). The official file is unchanged.
- Split sizes: train 8,356 samples / 565 items, val 1,712 / 127, test 1,729 / 128. `common.load_split` checks that every item sits in exactly one split, so augmented copies of an item are never divided between train and val.
- Metadata (`sample_id`, `item_id`, `team_id`, `provenance`, `generator`) never enters a model; it is used only for analysis (course rule).

### 1.2 Audio — 75 dimensions

**What is the raw data?** A WAV file is a time-domain waveform: 16,000 numbers per second, each the microphone amplitude at that instant. Clips last 0.5–5 s, so their length varies.

**Why MFCC instead of the raw numbers?** The class is carried by the timbre of the sound (which frequencies hold energy), not by individual amplitude values. Raw samples vary in length, change completely under a small time shift, and are very high-dimensional. MFCC (Mel-Frequency Cepstral Coefficients) is the classic audio feature that summarises timbre in a few numbers (Davis & Mermelstein, 1980). The course forbids deep models for image features; we stayed with classical features for audio as well.

**MFCC step by step (what is left after each step):**

| Step | What it does | Left for one recording |
|---|---|---|
| 0. Input | Waveform | ~12,800 numbers (0.8 s example) |
| 1. Pre-emphasis | `x[n] − 0.97·x[n−1]`: slightly boosts weak high frequencies | same length |
| 2. Framing | 25 ms window (400 samples), 10 ms hop (160 samples) | ~78 frames × 400 |
| 3. Hamming window | Tapers frame edges, reducing spurious frequencies caused by hard cuts (spectral leakage) | ~78 × 400 |
| 4. FFT → power spectrum | "How strong is each frequency in these 25 ms" — like the bouncing equaliser bars of a music player. N_FFT = 512 | ~78 × 257 |
| 5. Mel filterbank | Groups the 257 bars into 40: narrow groups in the bass, wide groups in the treble | ~78 × 40 |
| 6. log | Loudness is perceived on a ratio scale; a recording-level difference (a product) becomes a sum | ~78 × 40 |
| 7. DCT, keep first 20 coefficients | Describes the "silhouette" of the 40 bars with 20 numbers | **~78 × 20 = MFCC matrix** |

In one sentence: **MFCC describes the equaliser silhouette of the sound in every 25 ms with 20 numbers.** Nothing is learned; the same fixed recipe is applied to every recording.

**Time or frequency?** Audio is stored in the time domain. The FFT moves from time to frequency. One FFT over the whole clip would lose all timing information, so we first cut the clip into frames and take an FFT of each (short-time Fourier transform, STFT). The result is a time–frequency table (spectrogram).

**Mel scale / mel filters:** `mel = 2595·log10(1 + f/700)`. Roughly linear up to 1 kHz and logarithmic above: the ear hears the step from 100 to 200 Hz but barely the step from 8000 to 8100 Hz. The filterbank is 40 overlapping triangular filters equally spaced on the mel scale; each sums the power in its band. Benefits: fewer dimensions, fine detail smoothed out, resolution concentrated where it matters. *Point of criticism:* mel was designed for human hearing and speech; it is not guaranteed to be the best scale for drop sounds, just a standard compression that works.

**Why the DCT?** Neighbouring mel filters overlap, so the 40 log energies are strongly correlated. The DCT rewrites that curve as a sum of cosines: low-order coefficients describe the overall shape, high-order ones fine detail. Keeping the first 20 = compression + decorrelation (also helpful for role C's Gaussian NB, which assumes independent features). Rough reading: c0 ≈ total energy (loudness), c1 ≈ bass/treble balance (dull or bright), c2 ≈ a bump in the middle, later ones finer wiggles. "Cepstral" = the spectrum of the log spectrum.

**Parameter choices:** all standard values from the speech/audio literature (HTK, Kaldi, librosa), not tuned on our data.
- 25 ms: the classic compromise between time resolution and frequency resolution; a span over which sound is treated as stationary.
- 10 ms hop: 60 % overlap, so a short impact is not lost between frames.
- N_FFT = 512: the first power of two above 400; frequency resolution 16000/512 = 31.25 Hz.
- 40 mel filters / 20 MFCCs: common defaults (speech often uses 13; librosa's default is 20).

**Fixed size by pooling:** the models (SVM, softmax, NB) need equal-length vectors, while the MFCC matrix has ~48–500 rows. For every column (coefficient) we take the mean and standard deviation over all frames → 20 means + 20 stds. These are computed from each recording's own frames; no constants are hard-coded.
- Mean = typical value of that coefficient (overall timbre).
- Std = how much it changes over the clip (sharp impact + decay → large std).
- Cost: the order of frames is lost ("bag of frames"). Partly compensated by delta-MFCC and envelope features.

**The 75 dimensions (a design decision, not learned from data):**

| Part | Dimensions |
|---|---|
| MFCC mean + std | 20 + 20 |
| Delta-MFCC (frame-to-frame change), mean absolute value | 20 |
| Spectral: centroid (brightness), bandwidth (spread), roll-off (85 % energy frequency), flatness (noise-like vs tonal), ZCR (zero-crossing rate), log RMS (loudness) — mean + std each | 12 |
| Envelope: duration, log crest factor (peak/RMS, impact sharpness), time to peak | 3 |

No step learns from data (each sample is processed on its own) → no leakage risk. Code: `b_features.py::audio_features`. MFCC is implemented with numpy/scipy; no extra library.

### 1.3 Text — TF-IDF + TruncatedSVD

**TF-IDF:** a vocabulary is built from the training sentences; each sentence becomes a vector as long as the vocabulary. The value for each term is TF × IDF.
- TF: how often the term occurs in the sentence (`sublinear_tf` uses `1 + log(TF)`).
- IDF: `log((1+N)/(1+df)) + 1` — a term found in every sentence (`a`, `with`, `[MASK]`) gets a low weight, a rare term (`graphite`, `spiral`) a high weight.
- Each vector is then normalised to length 1. Very sparse: only a few of the 5,118 columns are non-zero.

Settings (common defaults, not tuned):
- `ngram_range=(1,2)`: pairs such as "soft rubber" and "metal blade" are kept too.
- `stop_words="english"`: empty words such as "the", "is" are removed.
- `min_df=2`: terms that appear in only one sentence (brand names, typos) are dropped.
- `sublinear_tf=True`: repetitions are damped with a log.

Vocabulary size **5,118** (from train, after filtering; `len(vocabulary_)`).

**TruncatedSVD (= LSA):** `X ≈ U Σ Vᵀ`, keeping the k largest singular values; each sentence is projected onto the k most informative directions. These directions often behave like "groups of words that occur together". Difference from PCA: no centring; centring a sparse matrix makes it dense and blows up memory.

**L2 normalisation (not regularisation!):** the SVD output is scaled to length 1; sentence length no longer matters, only direction (content) remains; the dot product equals cosine similarity.

**Why the explained variance is low and why that is fine:** at k = 48 it is ≈ 26 %. The 90–95 % rule from the lectures is a *reconstruction* criterion. Here the goal is to keep discriminative information compactly. TF-IDF variance is spread over thousands of rare terms, most unrelated to the class (brands, colours, item-specific phrases). Reaching 90 % would need hundreds or thousands of components, which the 500-dimension limit rules out anyway. Evidence: text alone reaches ≈ 0.91 validation macro F1.

This SVD is part of the Task 1 feature extraction; the PCA of Task 2 Q1 (on the whole fused vector) is a separate step.

**Choice of k — see 1.7.**

### 1.4 Attributes — 22 dimensions

All five schema attributes are used (no selection): `length_cm`, `weight_g`, `price_try`, `color`, `material`. (This is unrelated to the "intrinsic dimensionality" of Task 2 Q1, which is studied after PCA.)

- Numeric (3): `log1p(x) = log(1+x)`. The distributions are skewed (weight 1–1000 g, price 1–500 TL) and relative differences matter (5 → 10 g matters far more than 500 → 505 g). The log turns ratios into equal distances; the `+1` keeps it defined at zero.
- Categorical: one-hot color (14) + one-hot material (5). Numbering categories 0, 1, 2… would teach a fake order and distance ("gray lies between black and white"); with one-hot every category is equally far from every other. The category lists come from the schema → nothing is learned from data; an unknown category raises an error.

### 1.5 The "fit on train only" rule

Every step that learns from data has two sides: **fit** (learn parameters: vocabulary, IDF, SVD directions, scaler means/stds) and **transform** (apply what was learned). Fit uses train only; val and test are only transformed. Otherwise information from the evaluation data leaks into the model (**data leakage**) and results look better than they are. Our only learned feature step is text (TF-IDF + SVD); audio and attributes are computed per sample.

### 1.6 Fusion

- Fusion = combining modalities into a single representation for one model (course brief Task 1, 1c). Two options: **early fusion** (concatenate feature vectors — what we do) and **late fusion** (one model per modality, combine predictions).
- Order: image (168, role A's `a_data.py`: HOG 144 + RGB histogram 24) + audio (75) + text (k) + attributes (22).
- Course limit (page 4): "greater than 10 and less than 500" → 11–499; `common.FEATURE_DIMENSION_RANGE`.
- Scaling happens inside the models: softmax standardises itself, the SVM uses `StandardScaler`, Gaussian NB keeps one Gaussian per feature and is insensitive to scale.
- Risk for PCA/clustering: in distance-based methods the 168-dimensional image block may dominate.

### 1.7 Text SVD dimension sweep

**Goal:** k = 48 had been picked without justification; choose it on validation instead.

**Method (written down before seeing the results):**
- Candidates: k ∈ {8, 16, 32, 48, 64, 96, 128, 192}. Upper bound: the other blocks use 265 dimensions, total ≤ 499.
- For each k, TF-IDF + SVD fitted on train only and applied to val.
- Measured with validation macro F1 (the team's selection metric), using role C's models at their default settings so that only k changes:
  1. text alone + softmax → **primary criterion** (most sensitive to the quality of the text representation)
  2. fused + softmax, 3. fused + RBF SVM → checks (fused performance is saturated near 0.98, so small differences may be noise)
- No separate cross-validation: there is an official validation split and the team selects on validation macro F1. (With CV, folds would have to be grouped by `item_id` and TF-IDF/SVD refitted inside each fold.)
- **Selection rule:** the **smallest k** whose text-only F1 is within 0.01 of the best. If its fused SVM F1 is more than 0.005 below the best fused value, move to the next larger k. Rationale: differences are often at noise level; a smaller dimension means fewer parameters and more room in the budget.
- Command: `python b_features.py text-sweep --output artifacts/b-text-sweep` → `text_svd_sweep.csv`.

**Results** (`artifacts/b-text-sweep/text_svd_sweep.csv`, validation macro F1, 65 s):

| k | Explained variance | Fused dimension | Text + softmax | Fused + softmax | Fused + RBF SVM |
|---|---|---|---|---|---|
| 8 | 0.077 | 273 | 0.725 | 0.953 | 0.962 |
| 16 | 0.127 | 281 | 0.819 | 0.963 | 0.965 |
| 32 | 0.201 | 297 | 0.874 | 0.972 | 0.976 |
| 48 | 0.260 | 313 | 0.888 | 0.981 | **0.984** |
| 64 | 0.308 | 329 | 0.876 | 0.977 | 0.981 |
| 96 | 0.389 | 361 | 0.881 | 0.979 | 0.979 |
| 128 | 0.456 | 393 | 0.899 | 0.979 | 0.982 |
| 192 | 0.567 | 457 | **0.920** | **0.982** | 0.981 |

Observations:
- Text alone generally improves with k but not smoothly (48: 0.888 → 64: 0.876); this ~0.01 wobble shows the noise level. It has not saturated at 192; the cap comes from the dimension budget.
- Fused performance saturates after 32: every value for k = 48–192 lies between 0.977 and 0.984. A 0.003 difference is ≈ 5 of the 1,712 validation samples — not discriminative.
- Applying the pre-specified rule: best text-only F1 0.920 (k = 192); the only k above 0.910 is **192**. Fused SVM check: 0.981, 0.003 below the best 0.984 (< 0.005) → passes. **The rule selects k = 192.**

**Decision: k = 48 (a deliberate departure from the rule, reasons below).**

The pre-specified rule relied on the text-only criterion and selected 192. But the text block is never used alone; every Task 1 and Task 2 experiment uses the fused vector. On the fused criterion, 48 gives the highest validation macro F1 (SVM 0.984). The 144 extra dimensions beyond 48 add no information to the fused representation (0.977–0.984 for k = 48–192, differences at noise level). Further benefits of the smaller size:
- The fused vector stays at 313 dimensions (far from the 499 limit).
- Text is 15 % of the fused vector (42 % at k = 192) → it does not dominate standardised distances in PCA, clustering and label spreading.
- The effective sample size is closer to the number of items than of samples (565 training items; samples of one item are near-copies), so unnecessary dimensions raise the risk of overfitting.

Sentence for the report: "The pre-specified text-only criterion selected k = 192. Because the text block is only ever used inside the fused representation, and fused validation macro F1 saturates beyond k = 32 (0.977–0.984 for k = 48–192), we kept k = 48, which gives the best fused score with the smallest dimension." The departure is reported openly.

**What too many or too few dimensions do (general notes):**
- *Too many:* (1) curse of dimensionality — in high dimensions pairwise distances become similar, weakening distance-based methods such as k-NN, clustering and label spreading; (2) more parameters → overfitting (5 × d weights in softmax); (3) Gaussian NB assumes independence, so many correlated features count the same evidence repeatedly → overconfident probabilities; (4) after standardisation every feature has equal variance, so a block with more dimensions contributes more to distances; (5) course limit < 500.
- *Too few:* information loss (at k = 8, text alone 0.725, fused 0.962).
- The right dimension is decided by "how many dimensions does the data really live in" — exactly the intrinsic dimensionality question of Task 2 Q1.

### 1.8 Sanity checks and first results

- Each block alone with sklearn LogisticRegression (fit on train, scored on val) — a check only, not a report result (modality ablation belongs to role C): audio 0.62 · text 0.91 · attributes 0.95 validation macro F1. No constant columns.
- Role C's `role_c.evaluation.baseline train` run locally on the full fusion (k = 48, 313 dimensions) (`artifacts/c-reference`):

| Model | Val accuracy | Val macro F1 |
|---|---|---|
| RBF SVM (selected) | 0.984 | 0.984 |
| Soft-voting ensemble | 0.983 | 0.983 |
| Softmax (from scratch) | 0.981 | 0.981 |
| Gaussian NB | 0.930 | 0.930 |

**Why so high?** No direct leakage (item-level split; no validation item appears in train); these are validation results and the test split has not been used. But the task is easy in some modalities: attributes nearly give the class away (size/weight/material of a notebook vs a pen); text is masked for the class name but keeps words like "rubber", "pages", "blade". Further simplifiers: most synthetic samples are augmentations of real items (copies of their text and attributes); every group's items appear in all three splits, so a model can learn a group's style. The clustering stage will test whether clusters follow class, group or real/synthetic.

**Technical note:** the "divide by zero / overflow in matmul" warnings seen during runs are spurious flags from the BLAS library on macOS (Accelerate): they also appear for clean random matrices, the results are finite and match `einsum` exactly. They do not affect any computation.

### 1.9 Likely oral questions (short answers)

- *Why MFCC?* A standard classical audio feature that summarises timbre in a few numbers; the raw waveform is sensitive to length and shifts and is very high-dimensional.
- *Why 25 ms / 10 ms?* Standard compromise between time and frequency resolution; not tuned.
- *What did pooling lose?* The order of frames; partly compensated by delta and envelope features.
- *Why fit TF-IDF on train only?* IDF and SVD are learned from data; including val/test would leak.
- *Isn't 26 % variance low?* The goal is discrimination, not reconstruction; text alone reaches 0.91 F1.
- *Why k = 48 when your rule said 192?* See 1.7: the text block is only used inside the fusion, where 48 is best and the larger values add nothing.
- *Why one-hot?* To avoid giving categories a fake order and distance.
- *Why are the results so high?* See "Why so high?" above.

---

## Stage 2 — Task 2 Q1: PCA and intrinsic dimensionality

Code: `b_pca.py` (`analyze`, `compare`, `test`). Outputs: `artifacts/b-pca/`.

### 2.1 Method (written down before running)

- **Input:** the fused 313-dimensional training vectors (image 168, audio 75, text 48, attributes 22).
- **Preprocessing:** `StandardScaler` fitted on train, then PCA fitted on train (full SVD, so the first d components of one fit are exactly the d-component PCA). Val/test are only transformed.
- **Why standardise first:** features have very different units (log grams, MFCC values, HOG bins, one-hot 0/1). Without scaling, PCA would follow whichever feature has the largest raw variance. Standardised PCA = PCA on the correlation matrix: every feature starts with variance 1.
- **Intrinsic dimensionality, three views:**
  1. Components needed for 80/90/95/99 % of the variance (linear, variance-based).
  2. Participation ratio `(Σλ)² / Σλ²`: how many equally strong directions would give the same spread of eigenvalues.
  3. Levina–Bickel maximum-likelihood estimator with k = 10 and 20 nearest neighbours (MacKay–Ghahramani averaging): a local, non-linear estimate from how distances to neighbours grow. Exact duplicate rows are removed because zero distances break it.
  The same table is computed per block (image, audio, text, attributes).
- **Repeating Task 1 Q2(a):** for d ∈ {5, 10, 20, 40, 80} ∪ {components for 90, 95, 99 %}, role C's whole procedure is rerun on the d-dimensional PCA features: the same three classifiers (softmax from scratch, RBF SVM, Gaussian NB), the same hyperparameter grids, selection on validation macro F1, and the soft-voting ensemble. Role C's code is imported, not changed (`_select_settings`, `_fit_reference_models`, `metric_rows`).
- **Selection rule for d:** at each d take the best model's validation macro F1; choose the **smallest d within 0.005 of the best over all d**. Test is used once at the end with the frozen d and settings (`b_pca.py test`).
- Comparison baseline: role C's reference run without PCA (`artifacts/c-reference/metrics.csv`).

### 2.2 Results: intrinsic dimensionality (`intrinsic_dimension.csv`, `cumulative_variance.png`)

| Block | Dim | PCs for 80 % | 90 % | 95 % | 99 % | Participation ratio | MLE k=10 | MLE k=20 |
|---|---|---|---|---|---|---|---|---|
| fused | 313 | 79 | 122 | 159 | 214 | 47.3 | 6.4 | 7.4 |
| image | 168 | 26 | 43 | 60 | 91 | 20.6 | 6.7 | 7.7 |
| audio | 75 | 27 | 40 | 52 | 65 | 15.5 | 8.3 | 10.0 |
| text | 48 | 34 | 40 | 44 | 47 | 43.0 | 4.1 | 4.9 |
| attributes | 22 | 13 | 16 | 17 | 19 | 15.5 | 1.4 | 1.3 |

How to read it:
- **Linear (variance) view:** the fused vector needs 122 components for 90 % and 159 for 95 % — it compresses to ~40–50 % of its size, not to a handful of directions. Variance is spread out: PC1 explains only 7.2 %, PC2 6.0 %.
- **Participation ratio 47:** the eigenvalue spectrum behaves like ~47 equally strong directions.
- **Local (MLE) view:** ~6–7 for the fused data. Locally the samples lie on a much lower-dimensional surface than the linear count suggests. Two reasons: (1) PCA is linear — a curved low-dimensional surface needs many straight axes to cover; (2) many neighbours of a sample are augmented copies of the same item, which differ only along a few augmentation directions (rotation, brightness, gain, noise). The MLE therefore partly measures the "augmentation manifold". Caveat to state in the report.
- **Text:** 40 of 48 components for 90 % — the LSA output is already decorrelated and near full-rank (it *is* an SVD), so PCA cannot compress it further.
- **Attributes MLE ≈ 1.3 is not meaningful:** one-hot columns and item-level values make the data discrete (many identical rows, lattice-like distances), which violates the estimator's assumption of a continuous manifold. Report it with this caveat or omit it.
- **Image dominates the leading components** (`pc_block_loadings.csv`): 81 % of PC1's squared loadings and 97 % of PC2's come from the image block; audio dominates PC3, PC8, PC10. Text and attributes barely appear in the first 10 PCs — even though attributes alone are the strongest single modality (0.95 F1). PCA ranks directions by variance, not by class information.
- **PC1–PC2 scatter** (`pc1_pc2.png`): notebooks separate along PC1; pencils and pens sit together at the bottom left (elongated shapes → HOG); erasers and sharpeners overlap. Real and synthetic samples are fully mixed in the first two PCs.

**Each row of the table is a separate PCA.** "image" = PCA of the 168 image columns only, …, "fused" = one PCA of all 313 columns. Dimensions add up (168 + 75 + 48 + 22 = 313), component counts do not. Two reasons, separated with a counterfactual (blocks assumed independent = the union of the per-block eigenvalues):

| Level | Sum of separate blocks | Blocks independent | Actual fused PCA |
|---|---|---|---|
| 80 % | 26 + 27 + 34 + 13 = 100 | 95 | 79 |
| 90 % | 139 | 136 | 122 |
| 95 % | 173 | 168 | 159 |
| 99 % | 222 | 217 | 214 |

1. *100 → 95: fused PCA takes the strongest directions first, from whichever block.* After standardisation the total variance is 313 in both cases. Taking 80 % of every block separately is just one way to reach 80 % of the total; ranking all directions together and taking the largest first needs fewer.
2. *95 → 79: modalities share information.* A notebook is large and heavy: its image shape, its length/weight attributes and words such as "pages" and "cover" carry the same fact. One fused component can explain variance in several blocks at once.
At 99 % the gap almost closes (217 vs 214): shared information sits in the strong components; the weak trailing ones are mostly block-specific noise. Report sentence: "Fused PCA needs 21 fewer components than the separate blocks for 80 % of the variance; 16 of them are explained by information shared across modalities."

**How the fused components divide among the blocks** (`fused_block_composition.csv`). A fused component does not "come from" one block; it mixes all 313 columns. Two fractional measures:
- *Effective components* = sum of the block's share of squared loadings over the first m components (the four blocks add up to m).
- *Retained variance* = fraction of the block's own variance kept by the first m fused components, `Σ_{i≤m} λ_i ‖v_i,block‖² / block dimension` (exact for standardised data). A separate PCA of the block at level L keeps exactly L, so this is directly comparable.

| Level (fused m) | Image eff. (separate) / retained | Audio | Text | Attributes |
|---|---|---|---|---|
| 80 % (79) | 35.0 (26) / **87 %** | 16.2 (27) / 72 % | 19.8 (34) / **69 %** | 8.0 (13) / 81 % |
| 90 % (122) | 47.0 (43) / 92 % | 30.4 (40) / 86 % | 33.7 (40) / 91 % | 10.9 (16) / 90 % |
| 95 % (159) | 62.0 (60) / 96 % | 43.1 (52) / 93 % | 40.3 (44) / 97 % | 13.5 (17) / 95 % |
| 99 % (214) | 83.5 (91) / 99 % | 65.1 (65) / 99 % | 47.4 (47) / 100 % | 18.1 (19) / 99 % |

Reading it:
- **Image is favoured:** at 80 % it gets 35 effective components (more than the 26 it needs alone) and keeps 87 % of its variance. HOG features of neighbouring cells are strongly correlated, so the image block produces a few very large eigenvalues that win the ranking.
- **Text and audio lose out:** text keeps only 69 % and audio 72 % at the 80 % level. The text block is an SVD output, already decorrelated, so its variance is spread evenly over many small eigenvalues that rank low.
- **Attributes ride along:** 81 % retained with only 8 effective components (13 alone) — their variance is partly explained by components shared with other blocks (size/shape ↔ image).
- **Caveat:** retained variance measures what PCA keeps, not what is useful for classification. Text keeps the least variance yet is one of the most informative blocks (0.91 F1 alone). This is the same lesson as 2.3: PCA favours variance, not class information. It also motivates block weighting in the distance-based methods that follow.

**What the MLE estimate means.** In d dimensions the number of neighbours within radius r grows like r^d (line: double r → 2× neighbours; plane → 4×; volume → 8×). So the growth of neighbour distances reveals d. For each point, with T_j the distance to its j-th nearest neighbour, `d̂ = 1 / mean_j log(T_k / T_j)`: large ratios between far and near neighbours → low d; ratios near 1 (all neighbours equally far, typical of high dimension) → high d. Averaged over points (MacKay–Ghahramani). "Maximum likelihood" because the formula is the most likely d if neighbours follow the r^d law. PCA answers "how many straight axes cover the whole data set" (global, linear); MLE answers "how many dimensions does the data have around a point" (local). Analogy: a crumpled sheet of paper is 2-D at every point but needs 3 straight axes.

### 2.3 Results: Task 1 models on PCA features (`val_f1_by_dimension.csv/.png`, `pca_metrics.csv`, `pca_tuning.csv`)

Validation macro F1 (each model tuned on its grid at every d; time = whole grid + ensemble):

| d | Variance | Softmax | RBF SVM | Gaussian NB | Soft voting | Time (s) |
|---|---|---|---|---|---|---|
| 5 | 0.26 | 0.470 | 0.595 | 0.543 | 0.587 | 15 |
| 10 | 0.39 | 0.715 | 0.823 | 0.718 | 0.803 | 11 |
| 20 | 0.51 | 0.879 | 0.913 | 0.837 | 0.906 | 8 |
| 40 | 0.65 | 0.938 | 0.950 | 0.910 | 0.950 | 10 |
| 80 | 0.81 | 0.963 | 0.964 | 0.911 | 0.962 | 19 |
| **122** | 0.90 | 0.972 | **0.977** | 0.909 | 0.973 | 37 |
| 159 | 0.95 | 0.976 | 0.977 | 0.887 | 0.979 | 53 |
| 214 | 0.99 | 0.974 | 0.975 | 0.837 | 0.974 | 75 |
| no PCA (313, role C) | 1.00 | 0.981 | 0.984 | 0.930 | 0.983 | ~80 |

- **Selected by the rule: d = 122** (90 % of the variance), best model RBF SVM, validation macro F1 0.977. Selected settings are the same as without PCA: softmax l2 = 0.01, SVM C = 1 / gamma = "scale"; only NB changed (var_smoothing 1e-9 instead of 1e-5). Train / val for d = 122: SVM 0.999 / 0.977, softmax 0.984 / 0.972, NB 0.938 / 0.909, ensemble 0.992 / 0.973.
- **PCA never beats the full features.** Best PCA result 0.979 (ensemble, d = 159) vs 0.984 without PCA. Reason: PCA is unsupervised and keeps high-*variance* directions, not class-*discriminative* ones; low-variance directions (e.g. attributes, see 2.2) carry much of the class information and are partly dropped.
- **Large compression with small loss:** d = 40 (13 % of the dimensions, 65 % of the variance) keeps 0.950, i.e. 96–97 % of the full-feature F1. d = 20 still gives 0.913 with the SVM.
- **Non-linear vs linear at small d:** the RBF SVM is clearly ahead at d ≤ 20 (d = 10: 0.823 vs softmax 0.715). With few components, classes overlap more in a linear sense, and the kernel can still bend the boundary. The gap closes by d ≈ 80.
- **Gaussian NB is the exception:** it peaks at d = 40–80 (0.911) and falls as d grows (0.837 at d = 214), always below its no-PCA score (0.930). Expected "PCA decorrelates, so NB's independence assumption fits better" does not hold, because PCA decorrelates the *pooled* data, not the data *within each class*, which is what NB needs. In addition, NB weights every component equally, so the many low-variance, noisy trailing components add noise to its likelihood.
- **Cost:** below d = 80 the full grid search runs in ~10–20 s instead of ~80 s.
- **Test (run once, `artifacts/b-pca/test/`), macro F1, d = 122 vs no PCA:** softmax 0.924 vs 0.934, RBF SVM 0.918 vs 0.921, Gaussian NB 0.878 vs 0.914, ensemble 0.916 vs 0.927. Same conclusion as on validation: PCA costs a little, NB the most. Softmax, SVM and ensemble are 5–6 points lower on test than on validation (NB 2–3), with or without PCA, so the drop comes from the test split itself (role C's error analysis covers it), not from PCA.

### 2.4 Likely oral questions

- *Why standardise before PCA?* Features have different units; without it PCA follows raw scale, not structure.
- *Why fit PCA on train only?* PCA learns directions from data; fitting on val/test would leak.
- *Why do 90 % and the MLE disagree (122 vs ~7)?* One is linear and global, the other local and non-linear; plus near-duplicate augmentations make neighbourhoods look low-dimensional.
- *Why doesn't PCA improve accuracy?* It maximises variance, not class separation (that would be LDA, which is supervised). It removes some discriminative low-variance directions.
- *Why did Naive Bayes get worse with PCA?* Decorrelation is global, not within class; trailing components are noise that NB weights equally.
- *Why d = 122?* Pre-specified rule: smallest d within 0.005 of the best validation F1; it coincides with 90 % variance.

---

## Stage 3 — Task 2 Q2: Clustering the fused features

Code: `b_clusters.py fused --no-pca` (main), `b_clusters.py fused` (with PCA, robustness check). Outputs: `artifacts/b-clusters-no-pca/` (main), `artifacts/b-clusters/` (with PCA).

### 3.1 Method (written down before running)

- **Data:** training split only for fitting (8,356 samples). Validation samples are assigned to the fitted clusters (k-means, GMM) to check that the structure holds on unseen items. Test is not used.
- **Input: the fused 313-dimensional features, without PCA.** The brief asks to cluster "your features" and does not mention PCA. Clustering after PCA (90 % variance) was also run as a check (3.5); conclusions are the same.
- **Two weightings, both fitted on train:**
  - *standard*: standardise every feature (variance 1). A block's influence on distances then grows with its width (image: 168 of 313 columns).
  - *balanced*: standardise, then divide each block by √(its width), so every block has total variance 1 → equal say for image, audio, text and attributes. Motivated by Q1: PCA showed the image block dominating (87 % of its variance kept vs 69 % for text).
- **Three algorithms** (the course covers k-means and agglomerative clustering; the GMM is listed in the lecture under "distribution-based" methods):
  - *k-means* (k-means++ initialisation, 20 restarts; lecture slides 14–41): hard, roughly spherical clusters; minimises the sum of squared distances to the centroids (SSE / inertia).
  - *Agglomerative clustering with Ward linkage* (see "Ward" below).
  - *Gaussian mixture model, diagonal covariances, 3 restarts* (see "GMM" below).
- **K from 2 to 15.** Internal indices (no labels used):
  - *Silhouette* (−1…1): (b − a)/max(a, b), a = mean distance to own cluster, b = to the nearest other cluster. Higher = tighter and better separated.
  - *Calinski–Harabasz*: between-cluster / within-cluster dispersion, corrected for K. Higher is better.
  - *Davies–Bouldin*: average similarity of each cluster to its most similar one. Lower is better.
  - *Inertia* (k-means elbow) and *BIC* (GMM: −2·log-likelihood + number of parameters · log n; penalises extra clusters).
- **Rule for K (decided before running):** k-means and Ward → K with the highest silhouette; GMM → K with the lowest BIC. The other indices are reported to see whether they agree. K = 5 (the number of classes) is always evaluated as well, for a direct comparison with the labels.
- **External metrics** (labels used only for evaluation; lecture slide 64: "external index"), against `label`, `material`, `color`, `provenance`, `team_id`, `generator`:
  - *ARI* (adjusted Rand index): agreement on pairs (same/different group), corrected so that a random clustering scores ≈ 0.
  - *NMI*: shared information between clusters and the attribute, 0…1 (entropy-based, like the lecture's example "Entropy").
  - *Homogeneity* (each cluster contains one value), *completeness* (each value sits in one cluster), *V-measure* (their harmonic mean), *purity* (share of the majority value per cluster).
  - At K = 5: *matched accuracy* — best one-to-one mapping of clusters to classes (Hungarian algorithm), then accuracy.

#### Ward linkage — what it is

Ward is agglomerative hierarchical clustering, the algorithm from the lecture (slides 43–63): start with every point as its own cluster and repeatedly merge the two "closest" clusters until one is left; cutting the resulting tree (dendrogram) at any level gives K clusters. The algorithms differ only in how "closest" is defined. The lecture covers MIN (single link: closest pair of points), MAX (complete link: farthest pair), group average and centroid distance. **Ward** is one more definition: **merge the two clusters whose merger increases the total within-cluster sum of squares (SSE) the least.** The increase for clusters A and B is

`Δ(A, B) = |A|·|B| / (|A| + |B|) · ‖mean(A) − mean(B)‖²`

— the centroid distance, weighted so that merging two large clusters costs more than attaching a small one.

Why it fits here: it optimises the same quantity as k-means (SSE), but greedily and bottom-up, so it needs no initial centroids and no restarts and gives all K from one tree. Lecture limitations still apply: a merge cannot be undone, O(N²) memory (≈ 280 MB for our 8,356 points), and like k-means it prefers compact, similar-sized clusters. It has no rule for assigning a new point, so no validation check.

#### Gaussian mixture model (GMM) — what it is

k-means gives each point to exactly one centroid. A GMM instead assumes the data was generated by K Gaussian "blobs": to produce a sample, pick component j with probability π_j, then draw the sample from a normal distribution N(μ_j, Σ_j). The model is

`p(x) = Σ_j π_j · N(x | μ_j, Σ_j)`

and it is fitted with the **EM algorithm**, which alternates two steps much like k-means:
- **E-step:** for each point compute the *responsibility* r_ij = probability that component j produced point i (a soft assignment, e.g. 0.7 / 0.3, instead of k-means' hard 1 / 0).
- **M-step:** update every π_j, μ_j, Σ_j as responsibility-weighted averages (fraction of points, weighted mean, weighted covariance).
Repeat until the log-likelihood stops improving. The final cluster of a point is the component with the highest responsibility.

Differences from k-means: soft assignments; clusters can be ellipses of different sizes and orientations (k-means ≈ a GMM with equal spherical covariances and hard assignments); because it is a probability model, **BIC** can compare different K (a better likelihood must outweigh the extra parameters).

Our choice of *diagonal* covariances: each component keeps a separate variance for each feature but no correlations. A full covariance in 313 dimensions would need ~49,000 parameters per component, far too many for 8,356 samples. Weakness seen in our results: on one-hot columns (color, material) the within-component variance can collapse to almost zero, which gives a huge likelihood, so the GMM latches onto those discrete columns (3.3, finding 5). It also depends on the coordinate system and on initialisation (3.5).

### 3.2 Results: choosing K (`k_selection.csv`, `k_selection_{standard,balanced}.png`, `chosen_k.json`)

| Weighting | k-means (max silhouette) | Ward (max silhouette) | GMM (min BIC) |
|---|---|---|---|
| standard | K = 3 (sil 0.059) | K = 2 (sil 0.056) | K = 15 (edge) |
| balanced | K = 10 (sil 0.064) | K = 13 (sil 0.059) | K = 15 (edge) |

- **There is no clear cluster structure in the Euclidean sense.** Every silhouette is below 0.07 (near 0 means points are about as close to the neighbouring cluster as to their own); the curves are almost flat over K.
- **The indices disagree:** Calinski–Harabasz is highest at K = 2 for almost every configuration; Davies–Bouldin is best at large K (11–15, except standard GMM: 6); silhouette is nearly flat. BIC keeps decreasing up to K = 15, so the GMM "choice" is the edge of the range, not a real minimum (with 8,356 samples each extra component still raises the likelihood more than BIC's penalty). Report sentence: "Internal indices do not identify a natural number of clusters; we therefore also report K = 5, the number of classes."
- The rule was not changed after looking at the labels.

### 3.3 Results: what the clusters correspond to (`external_metrics.csv`, `external_nmi.png`, `contingency/`)

NMI on train (validation in brackets where the method can assign new points):

| Configuration | Label | Material | Color | Provenance | Team | Generator |
|---|---|---|---|---|---|---|
| standard · k-means · K = 5 | 0.35 (0.36) | 0.17 | 0.04 | 0.01 | 0.03 | 0.07 |
| standard · k-means · K = 3 (selected) | 0.34 (0.37) | 0.19 | 0.03 | 0.00 | 0.01 | 0.04 |
| standard · GMM · K = 15 | 0.40 (0.40) | 0.28 | 0.14 | 0.02 | 0.20 | 0.19 |
| **balanced · k-means · K = 5** | **0.63 (0.67)** | **0.61** | 0.09 | 0.01 | 0.07 | 0.09 |
| balanced · k-means · K = 10 (selected) | 0.57 (0.57) | 0.55 | 0.31 | 0.01 | 0.10 | 0.11 |
| balanced · GMM · K = 5 | 0.48 (0.46) | 0.48 | 0.19 | 0.01 | 0.04 | 0.08 |
| balanced · GMM · K = 15 | 0.40 (0.43) | 0.36 | **0.61** | 0.00 | 0.10 | 0.13 |
| balanced · Ward · K = 13 | 0.41 | 0.38 | 0.42 | 0.01 | 0.17 | 0.15 |

Matched accuracy at K = 5 (train / val): balanced k-means **0.68 / 0.71**, balanced GMM 0.59 / 0.59, standard k-means 0.48 / 0.49, standard GMM 0.47 / 0.50, Ward 0.46–0.49 (train). Chance level ≈ 0.20; supervised reference ≈ 0.98.

Findings:
1. **Block balancing is the most important choice.** k-means K = 5: label NMI 0.35 → 0.63, matched accuracy 0.48 → 0.68. In the standard weighting the 168 image columns dominate distances; balancing gives audio, text and attributes an equal say, and those carry most of the class information.
2. **Clusters follow material as much as class.** Balanced k-means K = 5 (`contingency/balanced_kmeans_k5_label.png`, `_material.csv`):
   - 990 pencils in a cluster whose samples are 1,002 / 1,013 **wood** → wooden pencils;
   - 1,526 erasers, 1,520 / 1,541 **rubber**;
   - 1,441 notebooks (mixed material);
   - 1,466 pens + 1,536 sharpeners + 449 pencils, all **plastic/metal** → "plastic stationery" (mechanical/plastic pencils land here, not with the wooden ones);
   - one mixed cluster (see 3).
   Pens and sharpeners merge; pencils split by material. The unsupervised structure is "what it is made of" as much as "what it is called"; in this data material and class are strongly linked (eraser ↔ rubber, wooden pencil ↔ wood).
3. **One cluster is a contributing group, not a class.** The mixed cluster (864 samples) holds all five classes in similar amounts; 407 of its samples come from group **G06** (75 % of G06's 540 training samples) and 160 from G14. G06 differs from the rest mostly in **audio** (mean absolute standardised shift 0.66) and **text** (0.50), much less in image (0.23) and attributes (0.18): a different recording setup and description style. Answers "do samples from different groups look different?" — for some groups, strongly enough to form their own cluster.
4. **Clusters never separate real from synthetic** (provenance NMI ≤ 0.02 everywhere). Most synthetic samples are augmentations of real items and stay next to their source item.
5. **The GMM in the balanced space clusters by colour at large K** (K = 15: colour NMI 0.61). Colour is 14 one-hot columns; inside a single-colour component these columns have near-zero variance, which a diagonal Gaussian rewards with a huge likelihood.
6. **Validation agrees with train** (balanced k-means NMI 0.67 vs 0.63; matched accuracy 0.71 vs 0.68): the structure is a property of the data, not of the particular training items.

**Are these results "bad"?** Far above chance (NMI ≈ 0, accuracy ≈ 0.2) but well below the supervised 0.98 — as expected: clustering never sees labels and finds the dominant natural structure, which here is material and contributing group as much as class. The gap is the answer to the question, not a failure. Low silhouettes describe the data (overlapping, non-spherical groups), not a bug.

### 3.4 Likely oral questions

- *How did you choose K?* Silhouette for k-means/Ward, BIC for GMM, fixed before running; the indices disagree and the data has no strong cluster structure, so we also report K = 5.
- *Why are silhouettes so low?* Classes overlap and form elongated, non-spherical groups in 313 dimensions; distances concentrate in high dimension.
- *Why did balancing help?* Equal weight per modality instead of per feature; the wide image block no longer dominates distances.
- *Do clusters correspond to classes?* Partly (NMI 0.63, matched accuracy 0.68); they follow material just as closely, merge pens with sharpeners, split pencils by wood/plastic, and one cluster is a contributing group (G06).
- *Real vs synthetic?* No: augmentations stay next to their source.
- *What is Ward?* Agglomerative clustering where the merge criterion is the smallest increase in within-cluster SSE.
- *What is a GMM / EM?* A mixture of K Gaussians fitted by alternating soft assignments (E-step) and weighted parameter updates (M-step); k-means is its hard, spherical special case.
- *Why diagonal covariances?* A full covariance in 313 dimensions has ~49,000 parameters per component.
- *ARI vs NMI?* ARI counts pairs placed together/apart, corrected for chance; NMI measures shared information. Both 0 for random, 1 for perfect agreement.
- *Why no PCA before clustering?* Not asked by the brief; with PCA k-means and Ward give the same results (3.5).

### 3.5 Robustness check: clustering after PCA (`b_clusters.py fused`, `artifacts/b-clusters/`)

Same experiment after a train-fitted PCA keeping 90 % of the variance (122 components standard, 111 balanced).

| Configuration (K = 5) | Label NMI, no PCA → PCA | Matched accuracy, no PCA → PCA |
|---|---|---|
| standard · k-means | 0.355 → 0.354 | 0.476 → 0.478 |
| balanced · k-means | 0.634 → 0.634 | 0.679 → 0.679 |
| standard · Ward | 0.346 → 0.373 | 0.463 → 0.466 |
| balanced · Ward | 0.338 → 0.335 | 0.493 → 0.482 |
| standard · GMM | 0.340 → 0.273 | 0.471 → 0.438 |
| balanced · GMM | 0.476 → 0.182 | 0.585 → 0.400 |

Selected K with PCA: k-means 7 / 12, Ward 2 / 15, GMM 15 / 15 (standard / balanced); maximum silhouette 0.066 / 0.079.

- **k-means and Ward barely change.** Both use Euclidean distances; PCA is a rotation (distances unchanged) followed by dropping the weakest 10 % of the variance, which moves distances very little. Oral point: "PCA before k-means mainly saves time; it does not change what k-means sees."
- **The diagonal GMM changes a lot** (balanced K = 5: NMI 0.48 → 0.18). Diagonal covariances are tied to the coordinate axes, so a rotation changes the model, and EM depends on initialisation; with PCA the GMM latched onto colour even at K = 5 (colour NMI 0.52). This instability is a reason not to rely on the GMM.
- All main conclusions hold with PCA: balancing matters most, clusters follow material, G06 forms its own cluster, real vs synthetic is never separated.

---

## Stage 4 — Task 2 Q3 (cluster part): Comparing structure across modalities

Code: `b_clusters.py modalities`. Outputs: `artifacts/b-clusters-modalities/`. (The fake-pair part of Q3 belongs to role A.)

### 4.1 Method (written down before running)

- **Question in the brief:** "Do the clusters obtained from images agree with the ones obtained from audio, text, and the attributes?"
- **Views:** image (168), audio (75), text (48), attributes (22), each clustered **on its own**; plus the balanced fused vector from Q2 as a reference. Each view is standardised on train; no PCA (same choice as Q2).
- **Algorithm: k-means only** (k-means++, 20 restarts): it was the best and most stable method in Q2 (the GMM was unstable, Ward cannot assign validation samples).
- **K:** K = 5 for every view (same number of clusters, so agreement scores are comparable), and separately the K with the highest silhouette per view (2–15).
- **Agreement between two views:** ARI and NMI between their cluster labels on the same samples (a 5 × 5 matrix). Cluster numbers do not need to match; both scores only look at which samples are grouped together. ARI ≈ 0 means the two views group samples no more alike than chance.
- **What each view's clusters follow:** NMI with label, material, colour, provenance, team, generator; matched accuracy at K = 5.
- **Item consistency:** for each physical item, the share of its samples that fall into the item's most common cluster, averaged over items (1 = every item stays in one cluster). Text and attributes are (almost) identical across the samples of an item, so they should score ≈ 1; image and audio vary between photos/drops, so lower values show how much within-item variation they carry.
- Validation samples are assigned to the train-fitted clusters and the same scores are computed, to check the structure holds on unseen items.

### 4.2 Results: what each view's clusters follow (`modality_targets.csv`, `modality_targets_k5.png`)

K = 5, train (validation in brackets where it matters):

| View | Item consistency | NMI label | Matched acc. | NMI material | NMI colour | NMI provenance | NMI team |
|---|---|---|---|---|---|---|---|
| image | 0.71 | 0.28 | 0.45 | 0.13 | 0.03 | 0.00 | 0.03 |
| audio | 0.71 | 0.06 | 0.32 | 0.04 | 0.02 | 0.10 | 0.18 |
| text | 0.95 | 0.23 | 0.46 | 0.17 | 0.07 | 0.00 | 0.22 |
| attributes | 1.00 | 0.56 | 0.67 (0.72) | 0.85 (0.87) | 0.15 | 0.00 | 0.04 |
| fused (balanced) | 0.93 | 0.63 | 0.68 (0.71) | 0.61 | 0.09 | 0.01 | 0.07 |

Silhouette-selected K per view (`modality_chosen_k.json`): image 6, audio 2, text 15, attributes 14, fused 10. At its own K:

- **attributes, K = 14:** NMI with colour = **0.97** — the 14 clusters are the 14 colours (the one-hot colour columns dominate distances once K is large enough).
- **text, K = 15:** NMI with team = **0.41** (val 0.47), with generator 0.34 — the clusters capture each group's writing style/template, not the object class (label 0.26).
- **audio, K = 2:** label NMI 0.002 — the two audio clusters are a loudness/recording split unrelated to class; at K = 5 audio follows team (0.18) and generator (0.22), i.e. recording set-up and augmentation, not the object.
- **image, K = 6:** label NMI 0.28 — weak class signal (shape/edges from HOG), barely affected by K.

Validation numbers are within ±0.05 of train for every view, so the structure is not a training-set artefact.

### 4.3 Results: do the views agree? (`modality_agreement.csv`, `modality_agreement_k5.png`, `modality_agreement_selected.png`)

ARI between views at K = 5 (train; validation is similar):

|  | image | audio | text | attributes | fused |
|---|---|---|---|---|---|
| image | 1 | 0.02 | 0.05 | 0.13 | 0.13 |
| audio |  | 1 | 0.03 | 0.04 | 0.12 |
| text |  |  | 1 | 0.14 | 0.26 |
| attributes |  |  |  | 1 | 0.54 |

NMI tells the same story (attributes–fused 0.60, attributes–text 0.19, attributes–image 0.16, image–text 0.07, image–audio 0.02).

**Answer to the question in the brief: no — the image clusters do not agree with audio, text or attribute clusters.** Every pair of single views has ARI ≤ 0.14, close to chance. Each modality groups the samples by a different factor:

| View | Groups samples mainly by | Evidence |
|---|---|---|
| image | object shape/class (weakly) | label NMI 0.28, the highest of the "perceptual" views |
| audio | recording conditions / augmentation | team 0.18, generator 0.22, provenance 0.10; label 0.06 |
| text | who wrote the description | team 0.41 at K = 15 |
| attributes | material, then colour | material 0.85 at K = 5, colour 0.97 at K = 14 |

The only pair with real agreement is **attributes vs fused (ARI 0.54)**: the Q2 clustering of the fused vector is mostly the attribute clustering. Even with block balancing, the attribute block is the most "clusterable" (low noise, few distinct values per item), so it dominates the k-means objective. Text is second (0.26); image and audio contribute little.

**Item consistency** confirms the expected difference between item-level and sample-level views: attributes (1.00) and text (0.95) put every sample of an item in the same cluster because they are (almost) constant per item; image (0.71) and audio (0.71) split an item's samples across clusters because different photos/drops (and synthetic augmentations) of the same object differ more than objects of different classes do in those feature spaces.

**Link to Task 1:** classification on the fused vector reaches ≈ 0.98 macro F1 while every unsupervised view is far from the classes. The class information exists in every modality but is not the *dominant* source of variance in any of them; supervision is what picks it out. This is also why Q6 (few labels) is interesting: a handful of labels must point the model at the right direction in a space whose main directions are material, colour, writer and recording set-up.

### 4.4 Likely oral questions

- **Why K = 5 for all views?** ARI/NMI between two clusterings depend on the number of clusters; equal K makes the matrix comparable. The selected-K run is reported separately as a check.
- **Why not compare cluster IDs directly?** Cluster numbers are arbitrary; ARI and NMI are permutation-invariant — they ask "are pairs of samples grouped together in both?"
- **ARI vs NMI?** ARI counts sample pairs and is corrected for chance (0 = random, can be negative); NMI is information-based (0 = independent), not chance-corrected, and grows slightly with K. Using both guards against artefacts of either.
- **Why does audio cluster by team?** Each group recorded with its own phone, surface and room; MFCCs and spectral stats capture the microphone and acoustics more strongly than the object's material. Synthetic audio augmentations (generator) add another non-class factor.
- **Why is text item-consistent but not class-aligned?** All samples of an item share one description, so consistency is near 1; but descriptions from the same group share vocabulary and templates, so TF-IDF/SVD distances are dominated by writing style.
- **Attributes K = 14 = colours — is that a bug?** No: colour is a 14-way one-hot; after standardisation each colour forms its own corner of the space, so silhouette is maximised by one cluster per colour.
- **Does disagreement mean fusion is pointless?** No — the opposite: the views carry different information, so combining them helps supervised models; for unsupervised clustering it means the result depends on which view dominates the distance.

## Stage 5 — Task 2 Q6: only k labelled samples per class

Code: `b_few_labels.py`. Outputs: `artifacts/b-few-labels/val/` (development), `artifacts/b-few-labels/test/` (final, run once). The first run is kept in `artifacts/b-few-labels/val-v1-apriori/`.

Brief: *"Assume that only k labelled samples per class are available. How close can you get to your Task 1 accuracy by using the unlabelled samples? Plot the accuracy as a function of k."*

### 5.1 Method

- **Labelled set:** for each k ∈ {1, 2, 3, 5, 10, 20, 50}, pick k **different items** per class and one random sample from each (so k labels = k distinct objects, not k augmentations of one object). All other training samples are used **without labels**. 10 random draws per k (seeds derived from 462, k, draw); we report mean ± std.
- **Classifier:** role C's from-scratch softmax with its Task 1 defaults (l2 = 0.01). The SVM cannot be used at k = 1 (its probability calibration needs several samples per class per fold), and softmax is within 0.3 points of the SVM with all labels.
- **Methods** (the unlabelled samples are used differently in each):

| Method | How the unlabelled samples are used |
|---|---|
| labelled only | not at all — baseline |
| PCA on unlabelled + softmax | scaler + PCA (90 %, d = 122, same as Q1) fitted on all train samples; softmax on the k·5 projected labelled samples |
| label spreading | kNN graph over all train samples (labelled + unlabelled); labels flow along the graph (Zhou et al. 2004); block-balanced standardized features, 50 neighbours, α = 0.2 |
| self-training | softmax on labelled → predict unlabelled → add the 100 most confident per class as pseudo-labels → refit; 10 rounds |

- **Hyperparameters are fixed, not tuned.** With k labels per class a realistic user has no labelled validation set, so tuning on our 1,712 labelled validation samples would cheat. Validation is only used to report the curve during development; test is used once at the end.
- **Reference line:** the Task 1 accuracy with all labels on the same split (role C reference run: RBF SVM 0.984 on validation).

### 5.2 First run with textbook settings, and why it failed (`val-v1-apriori/`)

The first run used the usual defaults: label spreading with 10 neighbours (in the PCA space), self-training with a 0.9 confidence threshold. Both were **worse than using the labelled samples alone** for k ≤ 10:

| k | labelled only | label spreading (10-NN) | self-training (threshold 0.9) |
|---|---|---|---|
| 1 | 0.333 | 0.324 | 0.204 |
| 5 | 0.660 | 0.502 | 0.484 |
| 10 | 0.773 | 0.584 | 0.728 |
| 50 | 0.931 | 0.762 | 0.935 |

Two diagnostics explained this without looking at more labels:

1. **The 10-NN graph is made of item islands.** An item has ~15 training samples (8,356 / 565). 54 % (standard features) to 79 % (balanced) of each sample's 10 nearest neighbours are samples of the **same item**. Labels spread within the labelled items and hardly reach the others. (The graph itself is good: 91–97 % of neighbours share the class, so connectivity, not quality, was the problem.) Fix: a neighbourhood well beyond the item size (50).
2. **Self-training collapsed into one class.** At k = 1 the macro F1 was 0.08 while accuracy was 0.20, i.e. almost everything was predicted as one class. The few confident early pseudo-labels were mostly wrong and of one class, and each refit made the model more sure of its mistake (confirmation bias). Fix: add pseudo-labels **class-balanced** (top 100 per predicted class each round), the standard remedy.

These are two changes justified by mechanisms, not a search over settings; both runs are kept and reported.

### 5.3 Results (validation, `curve.csv`, `accuracy_vs_k.png`, `details.csv`)

Mean validation accuracy over 10 draws (± std):

| k | labelled only | PCA + softmax | label spreading | self-training |
|---|---|---|---|---|
| 1 | 0.333 ± 0.05 | 0.264 ± 0.03 | **0.547 ± 0.09** | 0.410 ± 0.12 |
| 2 | 0.469 ± 0.04 | 0.329 ± 0.02 | **0.612 ± 0.06** | 0.520 ± 0.07 |
| 3 | 0.524 ± 0.05 | 0.395 ± 0.04 | **0.654 ± 0.06** | 0.596 ± 0.07 |
| 5 | 0.660 ± 0.04 | 0.449 ± 0.04 | 0.714 ± 0.04 | **0.751 ± 0.07** |
| 10 | 0.773 ± 0.02 | 0.579 ± 0.04 | 0.770 ± 0.02 | **0.806 ± 0.06** |
| 20 | 0.854 ± 0.03 | 0.748 ± 0.02 | 0.812 ± 0.02 | **0.863 ± 0.05** |
| 50 | 0.931 ± 0.01 | 0.897 ± 0.02 | 0.867 ± 0.01 | **0.932 ± 0.01** |
| Task 1 (all 8,356 labels) | 0.984 | | | |

Quality of what the unlabelled data received (train, unlabelled part): label-spreading labels are correct for 52 % (k = 1) → 87 % (k = 50) of the unlabelled samples; self-training pseudo-labels are correct for 46 % (k = 1), 82 % (k = 5), 98 % (k = 50).

**Answer to the question.**

- With 1 label per class (5 labels in total), label spreading reaches **0.55**, against 0.33 with the labels alone. The unlabelled samples are worth roughly +20 points, about as much as going from k = 1 to k = 3–5 labels.
- With 5–20 labels per class, self-training is best: **0.75 at k = 5, 0.86 at k = 20**.
- With 50 labels per class (250 in total, 3 % of the training labels), we reach **0.93**, i.e. 5 points below the 0.984 of Task 1. At this point the unlabelled data no longer adds anything over the labelled samples alone (0.931 vs 0.932).

**Interpretation.**

- **Graph methods help most when labels are scarcest.** The class structure is local: neighbours share the class 91–97 % of the time. But it is not global: Q2 showed that the main clusters follow material, not class. Label spreading uses the local structure. When labels are scarce this is worth a lot. As k grows, its smoothing over a fixed graph limits it (0.87 at k = 50, below the baseline).
- **Self-training needs a decent starting model.** Its pseudo-labels are only as good as the first classifier. It overtakes label spreading once that classifier is above ~65 % (k ≥ 5).
- **PCA as an unsupervised representation hurts at every k.** The softmax re-standardizes its inputs, so all 122 PCs get unit variance (whitening). The many low-variance components are mostly noise, but now they weigh as much as the leading ones. With few labelled samples the classifier then fits that noise. With all labels this costs little (Q1: 0.972 vs 0.981 macro F1), but with 5–250 labels it costs 7–20 points. A quick check with fewer PCs (47 = participation ratio) recovered most of the loss but never beat the baseline. Not reported as a method, because choosing d by validation accuracy would be tuning.
- **Variance across draws is large at small k** (std up to 0.12): which 5 objects get labelled matters a lot. Plausibly because an untypical labelled object (e.g. a plastic pencil, when Q2 showed material dominates the structure) sends its class in the wrong direction; not checked per draw.

### 5.3b Test results (run once, `artifacts/b-few-labels/test/`)

Same draws and settings. The Task 1 reference is role C's validation-selected RBF SVM: 0.921 test accuracy (0.984 on validation).

| k | labelled only | PCA + softmax | label spreading | self-training |
|---|---|---|---|---|
| 1 | 0.332 | 0.271 | **0.525** | 0.411 |
| 2 | 0.461 | 0.307 | **0.589** | 0.512 |
| 3 | 0.532 | 0.386 | **0.628** | 0.577 |
| 5 | 0.652 | 0.460 | 0.686 | **0.725** |
| 10 | 0.771 | 0.582 | 0.760 | **0.793** |
| 20 | 0.841 | 0.727 | 0.788 | 0.841 |
| 50 | **0.894** | 0.867 | 0.853 | 0.890 |

- Same ordering as on validation: label spreading best for k ≤ 3, self-training for k = 5–10, labelled-only catches up for k ≥ 20.
- k = 50 reaches 0.89, 3 points below the Task 1 test accuracy (0.921). On validation the gap was 5 points (0.93 vs 0.984). The gap is smaller on test because the fully supervised model also drops on test (0.984 → 0.921), while the few-label curves barely move (k = 1: 0.33 on both splits).
- The reference line uses the model selected on validation (RBF SVM), not the one that happens to be best on test (softmax 0.935); picking the best on test would be selecting on test.

### 5.4 Likely oral questions

- **Why draw labels from distinct items?** Samples of the same item are near-duplicates (augmentations, repeated photos). k samples of one item would be ~1 label of information and would make small k look worse than it is.
- **Is the validation curve tuned?** No grid search was done. The two changes after the first run fix failure mechanisms diagnosed from the graph (item islands) and the prediction distribution (collapse). Both runs are reported. Test is run once with the frozen settings.
- **What is label spreading?** Build a kNN graph over all samples. Each node starts with its label (one-hot) or zeros if unlabelled. Repeatedly set each node's label distribution to α × the average of its neighbours' + (1 − α) × its initial label, until it converges. The unlabelled nodes end up with the labels of the labelled nodes they are well connected to (cluster/manifold assumption). α = 0.2 lets labelled nodes change their label slightly if their neighbourhood disagrees (robust to noise).
- **What is self-training? Its risk?** Train on the labelled samples, label the unlabelled samples the model is most sure of, retrain, repeat. Risk: confirmation bias. Wrong pseudo-labels are never corrected and get reinforced. We saw this as class collapse in the first run.
- **Why does PCA not help, when Q1 said the data lives in ~7–47 dimensions?** The intrinsic dimension says where the data varies, not where the classes differ. The first PCs follow material, colour and group (Q2/Q3). PCA keeps them, and whitening inflates the noise in the rest.
- **Why softmax and not the SVM?** The calibrated SVM needs several samples per class for its internal folds (impossible at k = 1). Softmax is our from-scratch model and is within 0.3 points of the SVM with all labels.
- **Assumptions behind semi-supervised learning?** Cluster/smoothness assumption: nearby points share a label. It holds locally here (91–97 % same-class neighbours), but not for large clusters (Q2). This is why local graph methods work and plain clustering does not.
