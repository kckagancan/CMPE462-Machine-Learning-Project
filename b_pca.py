"""Task 2 Q1: PCA, intrinsic dimensionality, and the Task 1 model comparison on PCA features."""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from b_features import block_slices, load_fused
from common import CLASS_ORDER, DATA_DIR, SEED
from role_c.evaluation.baseline import _fit_reference_models, _select_settings
from role_c.evaluation.features import FeatureSplit
from role_c.evaluation.metrics import metric_rows, prediction_frame

VARIANCE_LEVELS = (0.80, 0.90, 0.95, 0.99)
FIXED_DIMENSIONS = (5, 10, 20, 40, 80)
SELECTION_TOLERANCE = 0.005
MLE_NEIGHBORS = (10, 20)
MODEL_ORDER = ("softmax", "rbf_svm", "gaussian_nb", "soft_voting")

# Reference palette (dataviz skill, light surface): categorical slots in fixed order.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"


# ---------------------------------------------------------------- PCA helpers

def fit_pca(X_train: np.ndarray) -> tuple[StandardScaler, PCA]:
    """Standardize on train, then a full PCA (components are nested, so any d is a prefix)."""
    scaler = StandardScaler().fit(X_train)
    pca = PCA(svd_solver="full", random_state=SEED).fit(scaler.transform(X_train))
    return scaler, pca


def project(scaler: StandardScaler, pca: PCA, X: np.ndarray, d: int) -> np.ndarray:
    return pca.transform(scaler.transform(X))[:, :d]


def components_for(ratios: np.ndarray, level: float) -> int:
    return int(np.searchsorted(np.cumsum(ratios), level) + 1)


def participation_ratio(eigenvalues: np.ndarray) -> float:
    """(sum λ)² / sum λ²: the number of equally strong directions with the same spread."""
    return float(eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum())


def mle_intrinsic_dimension(X: np.ndarray, k: int) -> float:
    """Levina–Bickel k-NN estimator with the MacKay–Ghahramani average.

    Exact duplicate rows are removed first because zero distances make the
    estimator undefined.
    """
    X = np.unique(X, axis=0)
    distances, _ = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    distances = distances[:, 1:]
    valid = distances[:, 0] > 0
    logs = np.log(distances[valid, -1:] / distances[valid, :-1])
    inverse_estimates = logs.sum(axis=1) / (k - 1)
    return float(1 / inverse_estimates.mean())


# ---------------------------------------------------------------- analysis

def analyze(args: argparse.Namespace) -> None:
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    train, meta = load_fused("train", dataset_path=args.dataset, splits_path=args.splits,
                             features_dir=args.features)
    blocks = {"fused": slice(None), **block_slices(train.block_dimensions)}

    rows, curves = [], {}
    for name, columns in blocks.items():
        X = StandardScaler().fit_transform(train.X[:, columns])
        pca = PCA(svd_solver="full").fit(X)
        ratios = pca.explained_variance_ratio_
        curves[name] = np.cumsum(ratios)
        row = {"block": name, "dimension": X.shape[1],
               "participation_ratio": participation_ratio(pca.explained_variance_)}
        row.update({f"components_{int(level * 100)}": components_for(ratios, level)
                    for level in VARIANCE_LEVELS})
        row.update({f"mle_k{k}": mle_intrinsic_dimension(X, k) for k in MLE_NEIGHBORS})
        rows.append(row)
        print(row, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(output / "intrinsic_dimension.csv", index=False)
    pd.DataFrame({name: pd.Series(curve) for name, curve in curves.items()}).to_csv(
        output / "cumulative_variance.csv", index_label="components_minus_1")

    plot_cumulative(curves, table, output / "cumulative_variance.png")
    scaler, pca = fit_pca(train.X)
    plot_projection(project(scaler, pca, train.X, 2), meta, pca.explained_variance_ratio_,
                    output / "pc1_pc2.png")
    loadings_by_block(pca, train.block_dimensions).to_csv(output / "pc_block_loadings.csv")
    composition = fused_block_composition(pca, train.block_dimensions)
    composition.to_csv(output / "fused_block_composition.csv", index=False)
    print(composition.round(3).to_string(index=False))


def fused_block_composition(pca: PCA, block_dimensions: dict[str, int]) -> pd.DataFrame:
    """How the leading fused components divide among the blocks at each variance level.

    effective_components: the sum of a block's share of squared loadings over the
    first m components (fractional; the blocks add up to m).
    retained_variance: the fraction of the block's own standardized variance kept
    by the first m components, sum_i λ_i ||v_i,block||² / block dimension. A
    separate PCA of the block keeps exactly the level itself, so this column can
    be compared with the per-block rows of intrinsic_dimension.csv.
    """
    ratios = pca.explained_variance_ratio_
    squared = pca.components_ ** 2
    rows = []
    for level in VARIANCE_LEVELS:
        m = components_for(ratios, level)
        row = {"level": level, "fused_components": m}
        for name, columns in block_slices(block_dimensions).items():
            share = squared[:m, columns].sum(axis=1)
            row[f"{name}_effective_components"] = float(share.sum())
            row[f"{name}_retained_variance"] = float(
                (pca.explained_variance_[:m] * share).sum() / block_dimensions[name]
            )
        rows.append(row)
    return pd.DataFrame(rows)


def loadings_by_block(pca: PCA, block_dimensions: dict[str, int], top: int = 10) -> pd.DataFrame:
    """Share of each leading component's squared loadings that falls in each block."""
    squared = pca.components_[:top] ** 2
    shares = {name: squared[:, columns].sum(axis=1)
              for name, columns in block_slices(block_dimensions).items()}
    frame = pd.DataFrame(shares, index=[f"PC{i + 1}" for i in range(len(squared))])
    frame["explained_variance_ratio"] = pca.explained_variance_ratio_[:top]
    return frame


# ---------------------------------------------------------------- model comparison

def compare(args: argparse.Namespace) -> None:
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    paths = dict(dataset_path=args.dataset, splits_path=args.splits, features_dir=args.features)
    train, _ = load_fused("train", **paths)
    val, _ = load_fused("val", **paths)
    scaler, pca = fit_pca(train.X)
    ratios = pca.explained_variance_ratio_
    variance_dims = {components_for(ratios, level): level for level in VARIANCE_LEVELS[1:]}
    dimensions = sorted(set(FIXED_DIMENSIONS) | set(variance_dims))

    tuning_frames, metric_frames, runs = [], [], {}
    for d in dimensions:
        train_d = _with_features(train, project(scaler, pca, train.X, d))
        val_d = _with_features(val, project(scaler, pca, val.X, d))
        start = time.perf_counter()
        settings, tuning = _select_settings(train_d, val_d, args.seed)
        models = _fit_reference_models(train_d, settings, args.seed)
        seconds = time.perf_counter() - start
        rows = [row for split, data in (("train", train_d), ("val", val_d))
                for name, model in models.items()
                for row in metric_rows(split, name, data.y, model.predict_proba(data.X))]
        metric_frames.append(pd.DataFrame(rows).assign(dimension=d))
        tuning_frames.append(tuning.assign(dimension=d))
        runs[d] = {"settings": settings, "seconds": seconds}
        best = max(r["f1"] for r in rows if r["split"] == "val" and r["scope"] == "overall")
        print(f"d={d}: best val macro F1 {best:.4f} ({seconds:.0f} s)", flush=True)

    metrics = pd.concat(metric_frames, ignore_index=True)
    metrics.to_csv(output / "pca_metrics.csv", index=False)
    pd.concat(tuning_frames, ignore_index=True).to_csv(output / "pca_tuning.csv", index=False)

    overall_val = metrics.query("split == 'val' and scope == 'overall'")
    curve = overall_val.pivot(index="dimension", columns="model", values="f1")
    best_per_d = curve.max(axis=1)
    chosen = int(best_per_d[best_per_d >= best_per_d.max() - SELECTION_TOLERANCE].index.min())
    chosen_model = str(curve.loc[chosen].idxmax())

    reference = _load_reference(args.reference)
    summary = curve.assign(best=best_per_d, seconds=[runs[d]["seconds"] for d in curve.index],
                           variance=[float(np.cumsum(ratios)[d - 1]) for d in curve.index])
    summary.to_csv(output / "val_f1_by_dimension.csv")
    plot_f1_curve(curve, reference, chosen, output / "val_f1_by_dimension.png")

    result = {
        "seed": args.seed,
        "selection": f"smallest d within {SELECTION_TOLERANCE} of the best validation macro F1 "
                     "of the best model at each d",
        "dimension": chosen,
        "explained_variance": float(np.cumsum(ratios)[chosen - 1]),
        "best_model": chosen_model,
        "model_settings": runs[chosen]["settings"],
        "validation_f1": curve.loc[chosen].to_dict(),
        "variance_dimensions": {f"{int(level * 100)}%": d for d, level in variance_dims.items()},
        "paths": {key: str(Path(value).resolve()) for key, value in paths.items()},
    }
    (output / "pca_reference.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def evaluate_test(args: argparse.Namespace) -> None:
    """Refit scaler, PCA, and the frozen settings on train; score test once."""
    reference = json.loads((args.run / "pca_reference.json").read_text())
    paths = reference["paths"]
    train, _ = load_fused("train", **paths)
    test, _ = load_fused("test", **paths)
    scaler, pca = fit_pca(train.X)
    d = reference["dimension"]
    train_d = _with_features(train, project(scaler, pca, train.X, d))
    test_d = _with_features(test, project(scaler, pca, test.X, d))
    models = _fit_reference_models(train_d, reference["model_settings"], reference["seed"])
    output = args.run / "test"
    output.mkdir(exist_ok=False)
    rows, predictions = [], []
    for name, model in models.items():
        probabilities = model.predict_proba(test_d.X)
        rows.extend(metric_rows("test", name, test_d.y, probabilities))
        predictions.append(prediction_frame("test", name, test_d.sample_ids, test_d.y, probabilities))
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    print(f"Test results for d={d} in {output}")


def _with_features(data: FeatureSplit, X: np.ndarray) -> FeatureSplit:
    return FeatureSplit(sample_ids=data.sample_ids, item_ids=data.item_ids, X=X, y=data.y,
                        block_dimensions={"pca": X.shape[1]})


def _load_reference(run: Path) -> pd.Series | None:
    path = run / "metrics.csv"
    if not path.exists():
        return None
    metrics = pd.read_csv(path)
    rows = metrics.query("split == 'val' and scope == 'overall'")
    return rows.set_index("model")["f1"]


# ---------------------------------------------------------------- plots

def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.tick_params(colors=INK_2, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_cumulative(curves: dict[str, np.ndarray], table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for color, (name, curve) in zip(SERIES, curves.items()):
        x = np.arange(1, len(curve) + 1)
        ax.plot(x, curve, color=color, linewidth=2, label=f"{name} ({len(curve)})")
    for level in (0.90, 0.95):
        ax.axhline(level, color=INK_2, linewidth=0.8, linestyle="--")
        ax.text(ax.get_xlim()[1], level, f" {int(level * 100)}%", va="center", color=INK_2,
                fontsize=8)
    fused = table.set_index("block").loc["fused"]
    ax.annotate(f"fused: {int(fused['components_90'])} components for 90%, "
                f"{int(fused['components_95'])} for 95%",
                xy=(fused["components_95"], 0.95), xytext=(0.2, 0.32),
                textcoords="axes fraction", color=INK, fontsize=8,
                arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.8})
    _style(ax, "Cumulative explained variance (standardized features, train)",
           "Number of principal components", "Explained variance")
    ax.set_ylim(0, 1.01)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, title="block (dimension)",
              title_fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_projection(Z: np.ndarray, meta: pd.DataFrame, ratios: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), dpi=150, sharex=True, sharey=True)
    groups = (("label", CLASS_ORDER), ("provenance", ("real", "synthetic")))
    for ax, (column, values) in zip(axes, groups):
        for color, value in zip(SERIES, values):
            mask = meta[column].to_numpy() == value
            ax.scatter(Z[mask, 0], Z[mask, 1], s=6, color=color, alpha=0.45, linewidths=0,
                       label=value)
        _style(ax, f"PC1–PC2 by {column}", f"PC1 ({ratios[0]:.1%})", f"PC2 ({ratios[1]:.1%})")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, markerscale=2.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_f1_curve(curve: pd.DataFrame, reference: pd.Series | None, chosen: int,
                  path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    x = curve.index.to_numpy()
    for color, model in zip(SERIES, MODEL_ORDER):
        ax.plot(x, curve[model], color=color, linewidth=2, marker="o", markersize=4, label=model)
        if reference is not None and model in reference:
            ax.axhline(reference[model], color=color, linewidth=0.8, linestyle=":")
    ax.axvline(chosen, color=INK_2, linewidth=0.8, linestyle="--")
    ax.text(chosen, 0.62, f" chosen d = {chosen}", color=INK_2, fontsize=8,
            transform=ax.get_xaxis_transform())
    ax.set_xscale("log")
    ax.set_xticks(x, [str(v) for v in x])
    ax.minorticks_off()
    _style(ax, "Validation macro F1 on PCA features (dotted: no PCA, 313 dims)",
           "Number of principal components d", "Validation macro F1")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "dataset.parquet")
    parser.add_argument("--splits", type=Path, default=DATA_DIR / "splits.csv")
    parser.add_argument("--features", type=Path, default=Path("artifacts"))
    commands = parser.add_subparsers(dest="command", required=True)
    analysis = commands.add_parser("analyze", help="Explained variance and intrinsic dimension")
    analysis.add_argument("--output", type=Path, required=True)
    comparison = commands.add_parser("compare", help="Task 1 models on PCA features, val only")
    comparison.add_argument("--output", type=Path, required=True)
    comparison.add_argument("--reference", type=Path, default=Path("artifacts/c-reference"))
    comparison.add_argument("--seed", type=int, default=SEED)
    test = commands.add_parser("test", help="Final test run with the frozen d and settings")
    test.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    {"analyze": analyze, "compare": compare, "test": evaluate_test}[args.command](args)


if __name__ == "__main__":
    main()
