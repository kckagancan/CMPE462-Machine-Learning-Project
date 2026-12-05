"""Task 2 Q2 and Q3: clustering the fused features and comparing clusters across modalities."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from b_features import block_slices, load_fused
from common import CLASS_ORDER, DATA_DIR, SEED

K_RANGE = range(2, 16)
VARIANCE_KEPT = 0.90
TARGETS = ("label", "material", "color", "provenance", "team_id", "generator")
ALGORITHMS = ("kmeans", "gmm", "ward")
REPRESENTATIONS = ("standard", "balanced")

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])


# ---------------------------------------------------------------- representation

def embed(X_train: np.ndarray, X_other: list[np.ndarray], block_dimensions: dict[str, int],
          kind: str, use_pca: bool = True) -> tuple[np.ndarray, list[np.ndarray], int]:
    """Standardize, optionally balance blocks, then optionally keep 90 % of the variance with PCA.

    "standard": every feature has variance 1, so a block's weight grows with its width.
    "balanced": each block is divided by sqrt(width), so every block has total variance 1.
    All steps are fitted on train only.
    """
    scaler = StandardScaler().fit(X_train)
    weights = np.ones(X_train.shape[1])
    if kind == "balanced":
        for name, columns in block_slices(block_dimensions).items():
            weights[columns] = 1 / np.sqrt(block_dimensions[name])

    def prepare(X):
        return scaler.transform(X) * weights

    if not use_pca:
        return prepare(X_train), [prepare(X) for X in X_other], X_train.shape[1]
    pca = PCA(n_components=VARIANCE_KEPT, svd_solver="full", random_state=SEED)
    Z_train = pca.fit_transform(prepare(X_train))
    return Z_train, [pca.transform(prepare(X)) for X in X_other], pca.n_components_


# ---------------------------------------------------------------- clustering

class WardClustering:
    """Agglomerative clustering with Ward linkage; one tree, cut at any K."""

    def __init__(self, Z: np.ndarray):
        self.tree = linkage(Z, method="ward")

    def labels(self, k: int) -> np.ndarray:
        return fcluster(self.tree, k, criterion="maxclust") - 1


def fit_cluster(algorithm: str, Z: np.ndarray, k: int, ward: WardClustering | None):
    """Return training labels and a model that can assign new rows (None for Ward)."""
    if algorithm == "kmeans":
        model = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Z)
        return model.labels_, model
    if algorithm == "gmm":
        model = GaussianMixture(n_components=k, covariance_type="diag", n_init=3,
                                random_state=SEED).fit(Z)
        return model.predict(Z), model
    return ward.labels(k), None


def internal_scores(Z: np.ndarray, labels: np.ndarray, model) -> dict[str, float]:
    scores = {
        "silhouette": metrics.silhouette_score(Z, labels, random_state=SEED),
        "calinski_harabasz": metrics.calinski_harabasz_score(Z, labels),
        "davies_bouldin": metrics.davies_bouldin_score(Z, labels),
    }
    if isinstance(model, KMeans):
        scores["inertia"] = model.inertia_
    if isinstance(model, GaussianMixture):
        scores["bic"] = model.bic(Z)
    return scores


def purity(target: np.ndarray, labels: np.ndarray) -> float:
    table = pd.crosstab(labels, target)
    return float(table.max(axis=1).sum() / len(labels))


def matched_accuracy(target: np.ndarray, labels: np.ndarray) -> float:
    """Accuracy after the best one-to-one cluster-to-class matching (Hungarian algorithm)."""
    table = pd.crosstab(labels, target).to_numpy()
    rows, columns = linear_sum_assignment(-table)
    return float(table[rows, columns].sum() / len(labels))


def external_scores(meta: pd.DataFrame, labels: np.ndarray) -> list[dict[str, float]]:
    rows = []
    for target in TARGETS:
        truth = meta[target].to_numpy()
        homogeneity, completeness, v_measure = metrics.homogeneity_completeness_v_measure(
            truth, labels)
        rows.append({"target": target, "ari": metrics.adjusted_rand_score(truth, labels),
                     "nmi": metrics.normalized_mutual_info_score(truth, labels),
                     "homogeneity": homogeneity, "completeness": completeness,
                     "v_measure": v_measure, "purity": purity(truth, labels),
                     "matched_accuracy": matched_accuracy(truth, labels)
                     if target == "label" and len(np.unique(labels)) == len(CLASS_ORDER)
                     else np.nan,
                     "n_values": int(pd.Series(truth).nunique())})
    return rows


def choose_k(selection: pd.DataFrame, algorithm: str) -> int:
    """Silhouette maximum for k-means and Ward; BIC minimum for the GMM."""
    rows = selection[selection["algorithm"] == algorithm]
    if algorithm == "gmm":
        return int(rows.loc[rows["bic"].idxmin(), "k"])
    return int(rows.loc[rows["silhouette"].idxmax(), "k"])


# ---------------------------------------------------------------- Q2: fused features

def cluster_fused(args: argparse.Namespace) -> None:
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    paths = dict(dataset_path=args.dataset, splits_path=args.splits, features_dir=args.features)
    train, meta_train = load_fused("train", **paths)
    val, meta_val = load_fused("val", **paths)

    selection_rows, external_rows, chosen = [], [], {}
    for kind in REPRESENTATIONS:
        Z, (Z_val,), n_components = embed(train.X, [val.X], train.block_dimensions, kind,
                                          use_pca=not args.no_pca)
        print(f"{kind}: clustering in {n_components} dimensions", flush=True)
        ward = WardClustering(Z)
        fitted = {}
        for algorithm in ALGORITHMS:
            for k in K_RANGE:
                labels, model = fit_cluster(algorithm, Z, k, ward)
                fitted[algorithm, k] = (labels, model)
                row = {"representation": kind, "algorithm": algorithm, "k": k,
                       **internal_scores(Z, labels, model)}
                row["nmi_label"] = metrics.normalized_mutual_info_score(
                    meta_train["label"], labels)
                selection_rows.append(row)
            print(f"  {algorithm} done", flush=True)

        selection = pd.DataFrame(selection_rows)
        selection = selection[selection["representation"] == kind]
        for algorithm in ALGORITHMS:
            k_best = choose_k(selection, algorithm)
            chosen[f"{kind}/{algorithm}"] = k_best
            for k, reason in ((k_best, "selected"), (len(CLASS_ORDER), "k=5")):
                labels, model = fitted[algorithm, k]
                splits = [("train", meta_train, labels)]
                if model is not None:
                    splits.append(("val", meta_val, model.predict(Z_val)))
                for split, meta, assigned in splits:
                    for row in external_scores(meta, assigned):
                        external_rows.append({"representation": kind, "algorithm": algorithm,
                                              "k": k, "choice": reason, "split": split, **row})
                if k == len(CLASS_ORDER):
                    write_contingency(output, f"{kind}_{algorithm}_k{k}", meta_train, labels)
            if algorithm == "kmeans":
                write_contingency(output, f"{kind}_{algorithm}_k{k_best}", meta_train,
                                  fitted[algorithm, k_best][0])

    selection = pd.DataFrame(selection_rows)
    selection.to_csv(output / "k_selection.csv", index=False)
    external = pd.DataFrame(external_rows)
    external.to_csv(output / "external_metrics.csv", index=False)
    (output / "chosen_k.json").write_text(json.dumps(chosen, indent=2) + "\n")
    print(json.dumps(chosen, indent=2))

    for kind in REPRESENTATIONS:
        plot_k_selection(selection[selection["representation"] == kind], kind,
                         output / f"k_selection_{kind}.png")
    plot_external(external[external["split"] == "train"], output / "external_nmi.png")


# ---------------------------------------------------------------- Q3: modalities

def item_consistency(item_ids: np.ndarray, labels: np.ndarray) -> float:
    """Mean share of an item's samples that fall in the item's most common cluster."""
    frame = pd.DataFrame({"item": item_ids, "cluster": labels})
    counts = frame.groupby(["item", "cluster"]).size()
    return float((counts.groupby(level=0).max() / counts.groupby(level=0).sum()).mean())


def cluster_modalities(args: argparse.Namespace) -> None:
    """Cluster each block on its own with k-means and compare the partitions."""
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    paths = dict(dataset_path=args.dataset, splits_path=args.splits, features_dir=args.features)
    train, meta_train = load_fused("train", **paths)
    val, meta_val = load_fused("val", **paths)

    views = {name: (train.X[:, columns], val.X[:, columns])
             for name, columns in block_slices(train.block_dimensions).items()}
    views["fused (balanced)"] = (train.X, val.X)

    selection_rows, assignments, chosen = [], {}, {}
    for name, (X_train, X_val) in views.items():
        kind = "balanced" if name.startswith("fused") else "standard"
        dims = train.block_dimensions if kind == "balanced" else {name: X_train.shape[1]}
        Z, (Z_val,), _ = embed(X_train, [X_val], dims, kind, use_pca=False)
        fitted = {}
        for k in K_RANGE:
            labels, model = fit_cluster("kmeans", Z, k, None)
            fitted[k] = (labels, model)
            selection_rows.append({"view": name, "k": k,
                                   "silhouette": metrics.silhouette_score(Z, labels,
                                                                          random_state=SEED)})
        scores = pd.DataFrame([r for r in selection_rows if r["view"] == name])
        chosen[name] = int(scores.loc[scores["silhouette"].idxmax(), "k"])
        for k, reason in ((len(CLASS_ORDER), "k=5"), (chosen[name], "selected")):
            labels, model = fitted[k]
            assignments[name, reason] = {"train": labels, "val": model.predict(Z_val), "k": k}
        print(f"{name}: selected K = {chosen[name]}", flush=True)

    pd.DataFrame(selection_rows).to_csv(output / "modality_k_selection.csv", index=False)
    (output / "modality_chosen_k.json").write_text(json.dumps(chosen, indent=2) + "\n")

    names = list(views)
    agreement_rows, target_rows = [], []
    for reason in ("k=5", "selected"):
        for split, meta in (("train", meta_train), ("val", meta_val)):
            for a in names:
                for b in names:
                    left = assignments[a, reason][split]
                    right = assignments[b, reason][split]
                    agreement_rows.append({
                        "choice": reason, "split": split, "view_a": a, "view_b": b,
                        "ari": metrics.adjusted_rand_score(left, right),
                        "nmi": metrics.normalized_mutual_info_score(left, right)})
                labels = assignments[a, reason][split]
                row = {"choice": reason, "split": split, "view": a,
                       "k": assignments[a, reason]["k"],
                       "item_consistency": item_consistency(meta["item_id"].to_numpy(), labels)}
                for score in external_scores(meta, labels):
                    row[f"nmi_{score['target']}"] = score["nmi"]
                    if score["target"] == "label":
                        row["ari_label"] = score["ari"]
                        row["matched_accuracy"] = score["matched_accuracy"]
                target_rows.append(row)

    agreement = pd.DataFrame(agreement_rows)
    agreement.to_csv(output / "modality_agreement.csv", index=False)
    targets = pd.DataFrame(target_rows)
    targets.to_csv(output / "modality_targets.csv", index=False)
    for reason in ("k=5", "selected"):
        rows = agreement[(agreement["choice"] == reason) & (agreement["split"] == "train")]
        plot_agreement(rows, names, reason, output / f"modality_agreement_{reason.replace('=', '')}.png")
    plot_modality_targets(targets[(targets["choice"] == "k=5") & (targets["split"] == "train")],
                          output / "modality_targets_k5.png")
    print(targets[(targets["split"] == "train")].round(3).to_string(index=False))


def plot_agreement(rows: pd.DataFrame, names: list[str], reason: str, path: Path) -> None:
    table = rows.pivot(index="view_a", columns="view_b", values="ari").reindex(
        index=names, columns=names)
    fig, ax = plt.subplots(figsize=(6.4, 5), dpi=150)
    ax.imshow(table.to_numpy(), cmap=BLUES, vmin=0, vmax=1)
    for (i, j), value in np.ndenumerate(table.to_numpy()):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=9,
                color="#ffffff" if value > 0.5 else INK)
    ax.set_xticks(range(len(names)), names, rotation=20, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(colors=INK_2, length=0, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    label = "K = 5" if reason == "k=5" else "K chosen by silhouette per view"
    ax.set_title(f"Agreement between k-means clusterings (ARI, train, {label})", loc="left",
                 color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_modality_targets(rows: pd.DataFrame, path: Path) -> None:
    columns = ["nmi_label", "nmi_material", "nmi_color", "nmi_provenance", "nmi_team_id",
               "item_consistency"]
    table = rows.set_index("view")[columns]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    ax.imshow(table.to_numpy(), cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for (i, j), value in np.ndenumerate(table.to_numpy()):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=9,
                color="#ffffff" if value > 0.5 else INK)
    ax.set_xticks(range(len(columns)), [c.replace("nmi_", "NMI ").replace("_", " ")
                                        for c in columns])
    ax.set_yticks(range(len(table)), table.index)
    ax.tick_params(colors=INK_2, length=0, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Per-modality k-means (K = 5, train): what each view's clusters follow",
                 loc="left", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_contingency(output: Path, name: str, meta: pd.DataFrame, labels: np.ndarray) -> None:
    """Cluster × value tables for label, material, provenance and team, plus matched accuracy."""
    folder = output / "contingency"
    folder.mkdir(exist_ok=True)
    for target in ("label", "material", "provenance", "team_id"):
        table = pd.crosstab(pd.Series(labels, name="cluster"), meta[target])
        table.to_csv(folder / f"{name}_{target}.csv")
    table = pd.crosstab(pd.Series(labels, name="cluster"), meta["label"])[list(CLASS_ORDER)]
    plot_contingency(table, name, folder / f"{name}_label.png")


# ---------------------------------------------------------------- plots

def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.tick_params(colors=INK_2, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_k_selection(selection: pd.DataFrame, kind: str, path: Path) -> None:
    panels = (("silhouette", "Silhouette (higher is better)"),
              ("calinski_harabasz", "Calinski–Harabasz (higher is better)"),
              ("davies_bouldin", "Davies–Bouldin (lower is better)"),
              ("nmi_label", "NMI with the class label (external)"))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), dpi=150, sharex=True)
    for ax, (column, title) in zip(axes.ravel(), panels):
        for color, algorithm in zip(SERIES, ALGORITHMS):
            rows = selection[selection["algorithm"] == algorithm]
            ax.plot(rows["k"], rows[column], color=color, linewidth=2, marker="o",
                    markersize=3.5, label=algorithm)
        _style(ax, title, "Number of clusters K", "")
        ax.axvline(len(CLASS_ORDER), color=INK_2, linewidth=0.8, linestyle=":")
    axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=INK_2)
    fig.suptitle(f"Choosing K — {kind} representation (dotted line: K = 5 classes)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_external(external: pd.DataFrame, path: Path) -> None:
    rows = external.assign(config=external["representation"] + " · " + external["algorithm"]
                           + " · K=" + external["k"].astype(str))
    table = rows.pivot_table(index="config", columns="target", values="nmi").reindex(
        columns=list(TARGETS))
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(table) + 1.4), dpi=150)
    image = ax.imshow(table.to_numpy(), cmap=BLUES, vmin=0, vmax=max(0.6, table.max().max()),
                      aspect="auto")
    for (i, j), value in np.ndenumerate(table.to_numpy()):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                color="#ffffff" if value > 0.35 else INK)
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.tick_params(colors=INK_2, length=0, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("NMI between clusters and each attribute (train)", loc="left", color=INK,
                 fontsize=11)
    fig.colorbar(image, ax=ax, fraction=0.03).outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_contingency(table: pd.DataFrame, name: str, path: Path) -> None:
    shares = table.div(table.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(6, 0.4 * len(table) + 1.4), dpi=150)
    ax.imshow(shares.to_numpy(), cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for (i, j), value in np.ndenumerate(table.to_numpy()):
        share = shares.to_numpy()[i, j]
        ax.text(j, i, str(value), ha="center", va="center", fontsize=8,
                color="#ffffff" if share > 0.5 else INK)
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), [f"cluster {c} (n={n})"
                                          for c, n in zip(table.index, table.sum(axis=1))])
    ax.tick_params(colors=INK_2, length=0, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"{name}: samples per cluster and class (shade = row share)", loc="left",
                 color=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "dataset.parquet")
    parser.add_argument("--splits", type=Path, default=DATA_DIR / "splits.csv")
    parser.add_argument("--features", type=Path, default=Path("artifacts"))
    commands = parser.add_subparsers(dest="command", required=True)
    fused = commands.add_parser("fused", help="Q2: cluster the fused features")
    fused.add_argument("--output", type=Path, required=True)
    fused.add_argument("--no-pca", action="store_true",
                       help="Cluster the standardized features directly, without PCA")
    modalities = commands.add_parser("modalities", help="Q3: compare clusters across modalities")
    modalities.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"fused": cluster_fused, "modalities": cluster_modalities}[args.command](args)


if __name__ == "__main__":
    main()
