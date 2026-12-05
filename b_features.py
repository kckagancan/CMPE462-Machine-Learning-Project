"""Audio, text, and attribute feature blocks, plus the fused loader used by Task 2."""

import argparse
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as arrow_dataset
from scipy.fft import dct, rfft
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer

from common import DATA_DIR, SEED, SPLITS, load_split, save_feature_block
from role_c.evaluation.features import FeatureSplit, load_feature_split


# Audio: 25 ms frames, 10 ms hop at 16 kHz.
SAMPLE_RATE = 16_000
FRAME, HOP, N_FFT = 400, 160, 512
N_MELS, N_MFCC = 40, 20
AUDIO_DIM = 2 * N_MFCC + N_MFCC + 2 * 6 + 3

# Text: TF-IDF followed by latent semantic analysis.
TEXT_COMPONENTS = 48

# Attributes: allowed categories come from the project schema, not from data.
NUMERIC_ATTRIBUTES = ("length_cm", "weight_g", "price_try")
COLORS = ("black", "white", "gray", "silver", "red", "orange", "yellow", "green", "blue",
          "purple", "pink", "brown", "transparent", "multi")
MATERIALS = ("plastic", "wood", "metal", "rubber", "mixed")
ATTRIBUTE_DIM = len(NUMERIC_ATTRIBUTES) + len(COLORS) + len(MATERIALS)

METADATA = ("item_id", "label", "team_id", "provenance", "generator", "color", "material")


# ---------------------------------------------------------------- audio

def decode_audio(payload: bytes | dict) -> np.ndarray:
    """Return a mono float waveform in [-1, 1] at 16 kHz from embedded WAV bytes."""
    if isinstance(payload, dict):
        payload = payload.get("bytes")
    if not isinstance(payload, bytes) or not payload:
        raise ValueError("Expected WAV bytes embedded in the Parquet file")
    rate, samples = wavfile.read(BytesIO(payload))
    if samples.dtype.kind == "i":
        samples = samples / float(np.iinfo(samples.dtype).max)
    elif samples.dtype.kind == "u":
        samples = (samples.astype(np.float64) - 128) / 128
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if rate != SAMPLE_RATE:
        divisor = np.gcd(rate, SAMPLE_RATE)
        samples = resample_poly(samples, SAMPLE_RATE // divisor, rate // divisor)
    return samples


def _mel_filterbank() -> np.ndarray:
    def to_mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    def to_hz(mel):
        return 700 * (10 ** (mel / 2595) - 1)

    edges = to_hz(np.linspace(0, to_mel(SAMPLE_RATE / 2), N_MELS + 2))
    bins = np.fft.rfftfreq(N_FFT, 1 / SAMPLE_RATE)
    lower, center, upper = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rising = (bins - lower) / (center - lower)
    falling = (upper - bins) / (upper - center)
    return np.maximum(0, np.minimum(rising, falling))


MEL_FILTERS = _mel_filterbank()
FREQUENCIES = np.fft.rfftfreq(N_FFT, 1 / SAMPLE_RATE)


def audio_features(samples: np.ndarray) -> np.ndarray:
    """Summarize one drop recording with MFCC, spectral, and envelope statistics.

    Layout: MFCC mean (20), MFCC std (20), delta-MFCC mean absolute value (20),
    mean and std of centroid, bandwidth, roll-off (kHz), flatness, zero-crossing
    rate, and log RMS (12), then duration, log crest factor, and time to peak (3).
    """
    duration = len(samples) / SAMPLE_RATE
    peak_index = int(np.argmax(np.abs(samples))) if len(samples) else 0
    if len(samples) < FRAME:
        samples = np.pad(samples, (0, FRAME - len(samples)))

    frame_count = 1 + (len(samples) - FRAME) // HOP
    index = np.arange(FRAME)[None, :] + HOP * np.arange(frame_count)[:, None]
    raw_frames = samples[index]
    emphasized = np.append(samples[0], samples[1:] - 0.97 * samples[:-1])
    frames = emphasized[index] * np.hamming(FRAME)
    power = np.abs(rfft(frames, n=N_FFT, axis=1)) ** 2 / N_FFT

    log_mel = np.log(power @ MEL_FILTERS.T + 1e-10)
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :N_MFCC]
    delta = np.gradient(mfcc, axis=0) if frame_count > 1 else np.zeros_like(mfcc)

    magnitude = np.sqrt(power) + 1e-12
    weights = magnitude / magnitude.sum(axis=1, keepdims=True)
    centroid = weights @ FREQUENCIES
    bandwidth = np.sqrt((weights * (FREQUENCIES - centroid[:, None]) ** 2).sum(axis=1))
    cumulative = np.cumsum(power, axis=1)
    rolloff = FREQUENCIES[np.argmax(cumulative >= 0.85 * cumulative[:, -1:], axis=1)]
    flatness = np.exp(np.log(power + 1e-12).mean(axis=1)) / (power.mean(axis=1) + 1e-12)
    zcr = np.mean(np.abs(np.diff(np.signbit(raw_frames), axis=1)), axis=1)
    log_rms = np.log(np.sqrt(np.mean(raw_frames ** 2, axis=1)) + 1e-8)
    spectral = np.column_stack(
        [centroid / 1000, bandwidth / 1000, rolloff / 1000, flatness, zcr, log_rms]
    )

    rms = np.sqrt(np.mean(samples ** 2)) + 1e-8
    envelope = [duration, np.log(np.max(np.abs(samples)) / rms + 1e-8), peak_index / SAMPLE_RATE]
    vector = np.concatenate([
        mfcc.mean(axis=0), mfcc.std(axis=0), np.abs(delta).mean(axis=0),
        np.column_stack([spectral.mean(axis=0), spectral.std(axis=0)]).ravel(), envelope,
    ])
    return vector.astype(np.float32)


def column_batches(dataset_path: Path, sample_ids: list[str], column: str):
    dataset = arrow_dataset.dataset(dataset_path, format="parquet")
    batches = dataset.to_batches(
        columns=["sample_id", column],
        filter=arrow_dataset.field("sample_id").isin(sample_ids),
        batch_size=64,
    )
    for batch in batches:
        yield from zip(batch.column("sample_id").to_pylist(), batch.column(column).to_pylist())


def extract_audio(dataset_path: Path, sample_ids: list[str]) -> np.ndarray:
    positions = {sample_id: index for index, sample_id in enumerate(sample_ids)}
    vectors = np.empty((len(sample_ids), AUDIO_DIM), dtype=np.float32)
    for sample_id, payload in column_batches(dataset_path, sample_ids, "audio"):
        try:
            vectors[positions.pop(sample_id)] = audio_features(decode_audio(payload))
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot extract features for audio {sample_id!r}") from error
    if positions:
        raise ValueError(f"Missing {len(positions)} recordings")
    return vectors


# ---------------------------------------------------------------- text

@dataclass
class TextEncoder:
    """TF-IDF + truncated SVD + L2 normalization, fitted on one training set."""

    components: int = TEXT_COMPONENTS
    seed: int = SEED

    def fit(self, texts) -> "TextEncoder":
        self.tfidf_ = TfidfVectorizer(
            lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=2,
            sublinear_tf=True,
        )
        counts = self.tfidf_.fit_transform(list(texts))
        components = min(self.components, counts.shape[1] - 1)
        if components < 1:
            raise ValueError("The training texts have too small a vocabulary for SVD")
        self.svd_ = TruncatedSVD(n_components=components, random_state=self.seed).fit(counts)
        return self

    def transform(self, texts) -> np.ndarray:
        reduced = self.svd_.transform(self.tfidf_.transform(list(texts)))
        return Normalizer().transform(reduced).astype(np.float32)


def fit_text_encoder(texts, **options) -> TextEncoder:
    return TextEncoder(**options).fit(texts)


# ---------------------------------------------------------------- attributes

def attribute_features(rows: pd.DataFrame) -> np.ndarray:
    """Log-scaled length, weight, price and one-hot color and material."""
    unknown = (set(rows["color"]) - set(COLORS)) | (set(rows["material"]) - set(MATERIALS))
    if unknown:
        raise ValueError(f"Unknown attribute categories: {sorted(unknown)}")
    numeric = np.log1p(rows[list(NUMERIC_ATTRIBUTES)].to_numpy(dtype=np.float64))
    color = (rows["color"].to_numpy()[:, None] == np.array(COLORS)[None, :])
    material = (rows["material"].to_numpy()[:, None] == np.array(MATERIALS)[None, :])
    return np.column_stack([numeric, color, material]).astype(np.float32)


# ---------------------------------------------------------------- extraction

def extract_blocks(dataset_path: Path, splits_path: Path, output: Path,
                   blocks: tuple[str, ...] = ("audio", "text", "attributes")) -> None:
    output.mkdir(parents=True, exist_ok=True)
    columns = ["text", "color", "material", *NUMERIC_ATTRIBUTES]
    rows = {split: load_split(split, columns=columns, dataset_path=dataset_path,
                              splits_path=splits_path) for split in SPLITS}
    encoder = fit_text_encoder(rows["train"]["text"]) if "text" in blocks else None
    for split, frame in rows.items():
        sample_ids = frame["sample_id"].tolist()
        vectors = {}
        if "audio" in blocks:
            vectors["audio"] = extract_audio(dataset_path, sample_ids)
        if "text" in blocks:
            vectors["text"] = encoder.transform(frame["text"])
        if "attributes" in blocks:
            vectors["attributes"] = attribute_features(frame)
        for name, X in vectors.items():
            path = output / f"{name}_{split}.npz"
            save_feature_block(path, sample_ids, X)
            print(f"{path}: {X.shape[0]} samples x {X.shape[1]} features", flush=True)


# ---------------------------------------------------------------- fused loading

def load_fused(split: str, *, dataset_path: str | Path = DATA_DIR / "dataset.parquet",
               splits_path: str | Path = DATA_DIR / "splits.csv",
               features_dir: str | Path = "artifacts") -> tuple[FeatureSplit, pd.DataFrame]:
    """Fused features in image, audio, text, attributes order with analysis metadata."""
    data = load_feature_split(split, dataset_path=dataset_path, splits_path=splits_path,
                              features_dir=features_dir)
    meta = load_split(split, columns=METADATA, dataset_path=dataset_path, splits_path=splits_path)
    if not np.array_equal(meta["sample_id"].to_numpy(dtype=str), data.sample_ids):
        raise ValueError("Metadata rows do not match the fused feature rows")
    return data, meta


def block_slices(block_dimensions: dict[str, int]) -> dict[str, slice]:
    """Column range of each block inside the fused matrix."""
    slices, start = {}, 0
    for name, width in block_dimensions.items():
        slices[name] = slice(start, start + width)
        start += width
    return slices


# ---------------------------------------------------------------- text dimension sweep

SWEEP_COMPONENTS = (8, 16, 32, 48, 64, 96, 128, 192)


def sweep_text_components(dataset_path: Path, splits_path: Path, features_dir: Path,
                          output: Path, components: tuple[int, ...] = SWEEP_COMPONENTS) -> None:
    """Score each SVD size on validation: text alone and fused with the other blocks.

    Encoders and classifiers are fit on train only. Classifiers use the role C
    defaults (softmax l2=0.01, RBF SVM C=1, gamma="scale") so that only the text
    dimension changes between rows.
    """
    from sklearn.metrics import f1_score

    from common import CLASS_TO_INDEX, load_feature_block
    from role_c.models import make_model

    def macro_f1(name, X_train, X_val):
        model = make_model(name).fit(X_train, y_train, groups=item_ids)
        return f1_score(y_val, model.predict(X_val), average="macro")

    train = load_split("train", columns=["item_id", "label", "text"],
                       dataset_path=dataset_path, splits_path=splits_path)
    val = load_split("val", columns=["label", "text"], dataset_path=dataset_path,
                     splits_path=splits_path)
    y_train = train["label"].map(CLASS_TO_INDEX).to_numpy()
    y_val = val["label"].map(CLASS_TO_INDEX).to_numpy()
    item_ids = train["item_id"].to_numpy()
    others = {
        split: np.column_stack([
            load_feature_block(features_dir / f"{block}_{split}.npz", frame["sample_id"])
            for block in ("image", "audio", "attributes")
        ])
        for split, frame in (("train", train), ("val", val))
    }

    rows = []
    for k in components:
        encoder = fit_text_encoder(train["text"], components=k)
        text_train, text_val = encoder.transform(train["text"]), encoder.transform(val["text"])
        fused_train = np.column_stack([others["train"], text_train])
        fused_val = np.column_stack([others["val"], text_val])
        rows.append({
            "components": k,
            "vocabulary": len(encoder.tfidf_.vocabulary_),
            "explained_variance": float(encoder.svd_.explained_variance_ratio_.sum()),
            "fused_dimension": fused_train.shape[1],
            "text_softmax_val_f1": macro_f1("softmax", text_train, text_val),
            "fused_softmax_val_f1": macro_f1("softmax", fused_train, fused_val),
            "fused_rbf_svm_val_f1": macro_f1("rbf_svm", fused_train, fused_val),
        })
        print(rows[-1], flush=True)

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "text_svd_sweep.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "dataset.parquet")
    parser.add_argument("--splits", type=Path, default=DATA_DIR / "splits.csv")
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract", help="Write audio, text, and attribute blocks")
    extract.add_argument("--output", type=Path, required=True)
    extract.add_argument("--blocks", nargs="+", default=["audio", "text", "attributes"],
                         choices=["audio", "text", "attributes"])
    sweep = commands.add_parser("text-sweep", help="Compare SVD sizes on validation")
    sweep.add_argument("--features", type=Path, default=Path("artifacts"))
    sweep.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "extract":
        extract_blocks(args.dataset, args.splits, args.output, tuple(args.blocks))
    else:
        sweep_text_components(args.dataset, args.splits, args.features, args.output)


if __name__ == "__main__":
    main()
