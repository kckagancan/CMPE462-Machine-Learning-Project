"""Task 2 Q6: only k labelled samples per class; how much do the unlabelled samples help?

For each k, labelled samples are drawn from k different items per class (repeated with
different seeds); every other training sample is used without its label. Four methods:

  supervised       role C softmax on the k * 5 labelled samples only (no unlabelled data)
  pca              scaler + PCA fitted on all training samples (unlabelled), then softmax
  label_spreading  kNN-graph label spreading over labelled + unlabelled samples
                   (block-balanced standardized features, 50 neighbours)
  self_training    softmax on the fused features, adding pseudo-labels class by class

Hyperparameters are fixed, not tuned: with k labels per class there is no labelled
validation set large enough to tune them. A first run with textbook settings (10
neighbours; a 0.9 confidence threshold) failed for two reasons found without labels
(10-NN graph = mostly samples of the same item; pseudo-labels collapsing into one class),
so the graph is widened beyond the item size and pseudo-labels are added class-balanced.
Accuracy is measured on validation while developing and once on test at the end
(`--split test`).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelSpreading

from b_features import block_slices, load_fused
from common import DATA_DIR, SEED
from role_c.models import make_model

K_VALUES = (1, 2, 3, 5, 10, 20, 50)
REPEATS = 10
METHODS = ("supervised", "pca", "label_spreading", "self_training")
LEGEND = {"supervised": "labelled only", "pca": "PCA on unlabelled + softmax",
          "label_spreading": "label spreading", "self_training": "self-training"}
VARIANCE_KEPT = 0.90  # same representation as Task 2 Q1 (d = 122)
SPREAD_NEIGHBORS = 50  # an item has ~15 training samples; the graph must reach other items
SPREAD_ALPHA = 0.2
PSEUDO_PER_CLASS = 100  # pseudo-labels added per class and round (class-balanced)
SELF_TRAINING_ROUNDS = 10

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"


# ---------------------------------------------------------------- labelled subset

def draw_labelled(y: np.ndarray, item_ids: np.ndarray, k: int, rng) -> np.ndarray:
    """k samples per class, each from a different item (one random sample per chosen item)."""
    chosen = []
    for label in np.unique(y):
        rows = np.flatnonzero(y == label)
        items = rng.choice(np.unique(item_ids[rows]), size=k, replace=False)
        for item in items:
            chosen.append(rng.choice(rows[item_ids[rows] == item]))
    return np.array(chosen)


# ---------------------------------------------------------------- methods

def softmax():
    return make_model("softmax")  # role C defaults: l2 = 0.01, 500 iterations


def balanced_view(X_train: np.ndarray, block_dimensions: dict[str, int]):
    """Standardize on all training samples, then give every block total variance 1."""
    scaler = StandardScaler().fit(X_train)
    weights = np.ones(X_train.shape[1])
    for name, columns in block_slices(block_dimensions).items():
        weights[columns] = 1 / np.sqrt(block_dimensions[name])
    return lambda X: scaler.transform(X) * weights


def self_train(X: np.ndarray, y: np.ndarray, labelled: np.ndarray):
    """Self-training with class-balanced pseudo-labels; added labels are kept for good.

    Each round, the PSEUDO_PER_CLASS most confident unlabelled samples predicted as each
    class get that class, so no class can take over the pseudo-labelled set.
    """
    pseudo = np.full(len(X), -1)
    pseudo[labelled] = y[labelled]
    model = softmax().fit(X[labelled], y[labelled])
    added = 0
    for _ in range(SELF_TRAINING_ROUNDS):
        pool = np.flatnonzero(pseudo == -1)
        if len(pool) == 0:
            break
        proba = model.predict_proba(X[pool])
        predicted = proba.argmax(axis=1)
        for label in np.unique(y):
            candidates = np.flatnonzero(predicted == label)
            best = candidates[np.argsort(-proba[candidates, label])[:PSEUDO_PER_CLASS]]
            pseudo[pool[best]] = label
            added += len(best)
        known = np.flatnonzero(pseudo != -1)
        model = softmax().fit(X[known], pseudo[known])
    extra = np.setdiff1d(np.flatnonzero(pseudo != -1), labelled)
    pseudo_accuracy = float((pseudo[extra] == y[extra]).mean()) if len(extra) else np.nan
    return model, added, pseudo_accuracy


def run_methods(X_train, Z_train, B_train, y_train, X_eval, Z_eval, B_eval, labelled):
    """Predictions on the evaluation split for every method, plus semi-supervised details.

    X: fused features, Z: PCA scores, B: block-balanced standardized features.
    """
    predictions, details = {}, {}
    predictions["supervised"] = softmax().fit(X_train[labelled], y_train[labelled]).predict(X_eval)
    predictions["pca"] = softmax().fit(Z_train[labelled], y_train[labelled]).predict(Z_eval)

    targets = np.full(len(Z_train), -1)
    targets[labelled] = y_train[labelled]
    spreading = LabelSpreading(kernel="knn", n_neighbors=SPREAD_NEIGHBORS, alpha=SPREAD_ALPHA,
                               max_iter=100).fit(B_train, targets)
    predictions["label_spreading"] = spreading.predict(B_eval)
    unlabelled = np.setdiff1d(np.arange(len(B_train)), labelled)
    details["spreading_train_accuracy"] = float(
        (spreading.transduction_[unlabelled] == y_train[unlabelled]).mean())

    model, added, pseudo_accuracy = self_train(X_train, y_train, labelled)
    predictions["self_training"] = model.predict(X_eval)
    details["self_training_added"] = added
    details["self_training_pseudo_accuracy"] = pseudo_accuracy
    return predictions, details


# ---------------------------------------------------------------- experiment

def run(args: argparse.Namespace) -> None:
    output = args.output / args.split
    output.mkdir(parents=True, exist_ok=True)
    paths = {"dataset_path": args.dataset, "splits_path": args.splits,
             "features_dir": args.features}
    train, _ = load_fused("train", **paths)
    evaluation, _ = load_fused(args.split, **paths)

    # Unsupervised representation: fitted on all training samples, labels never used.
    scaler = StandardScaler().fit(train.X)
    pca = PCA(n_components=VARIANCE_KEPT, svd_solver="full", random_state=SEED)
    Z_train = pca.fit_transform(scaler.transform(train.X))
    Z_eval = pca.transform(scaler.transform(evaluation.X))
    print(f"PCA keeps {pca.n_components_} components ({VARIANCE_KEPT:.0%} of the variance)")
    balance = balanced_view(train.X, train.block_dimensions)
    B_train, B_eval = balance(train.X), balance(evaluation.X)

    rows, detail_rows = [], []
    for k in K_VALUES:
        for repeat in range(REPEATS):
            rng = np.random.default_rng([args.seed, k, repeat])
            labelled = draw_labelled(train.y, train.item_ids, k, rng)
            predictions, details = run_methods(train.X, Z_train, B_train, train.y, evaluation.X,
                                               Z_eval, B_eval, labelled)
            for method, predicted in predictions.items():
                rows.append({"k": k, "repeat": repeat, "method": method,
                             "accuracy": accuracy_score(evaluation.y, predicted),
                             "macro_f1": f1_score(evaluation.y, predicted, average="macro")})
            detail_rows.append({"k": k, "repeat": repeat, **details})
        done = pd.DataFrame(rows).query("k == @k").groupby("method")["accuracy"].mean()
        print(f"k = {k:>2}: " + ", ".join(f"{m} {done[m]:.3f}" for m in METHODS))

    results = pd.DataFrame(rows)
    results.to_csv(output / "runs.csv", index=False)
    pd.DataFrame(detail_rows).to_csv(output / "details.csv", index=False)
    summary = (results.groupby(["method", "k"])[["accuracy", "macro_f1"]]
               .agg(["mean", "std"]).reset_index())
    summary.columns = ["method", "k", "accuracy_mean", "accuracy_std", "f1_mean", "f1_std"]
    summary.to_csv(output / "curve.csv", index=False)

    reference = task1_reference(args.reference, args.split)
    plot_curve(summary, reference, args.split, output / "accuracy_vs_k.png")
    (output / "settings.json").write_text(json.dumps({
        "seed": args.seed, "split": args.split, "k_values": K_VALUES, "repeats": REPEATS,
        "labelled_sampling": "k distinct items per class, one random sample per item",
        "representation": f"StandardScaler + PCA {VARIANCE_KEPT:.0%} on all train samples",
        "pca_components": int(pca.n_components_),
        "softmax": "role C defaults (l2 = 0.01, learning_rate = 1.0, max_iter = 500)",
        "label_spreading": {"kernel": "knn", "n_neighbors": SPREAD_NEIGHBORS,
                            "alpha": SPREAD_ALPHA,
                            "features": "block-balanced standardized fused features"},
        "self_training": {"features": "fused features", "pseudo_per_class": PSEUDO_PER_CLASS,
                          "max_rounds": SELF_TRAINING_ROUNDS},
        "task1_reference_accuracy": reference,
    }, indent=2))


def task1_reference(run: Path, split: str) -> dict[str, float] | None:
    """Overall accuracy of the Task 1 models (role C reference run) on the same split."""
    path = run / ("test" if split == "test" else "") / "metrics.csv"
    if not path.exists():
        print(f"No Task 1 reference at {path}; the plot has no reference line")
        return None
    metrics = pd.read_csv(path).query("split == @split and scope == 'overall'")
    accuracy = metrics.set_index("model")["accuracy"].to_dict()
    # The line shows the model role C selected on validation, never the best one on test.
    accuracy["selected"] = json.loads((run / "reference.json").read_text())["best_model"]
    return accuracy


# ---------------------------------------------------------------- plot

def plot_curve(summary: pd.DataFrame, reference: dict[str, float] | None, split: str,
               path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    for color, method in zip(SERIES, METHODS):
        part = summary.query("method == @method").sort_values("k")
        x, mean, std = part["k"], part["accuracy_mean"], part["accuracy_std"]
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)
        ax.plot(x, mean, color=color, linewidth=2, marker="o", markersize=4,
                label=LEGEND[method])
    if reference:
        best = reference["selected"]
        ax.axhline(reference[best], color=INK_2, linewidth=1, linestyle="--")
        ax.text(K_VALUES[0], reference[best] + 0.008,
                f"Task 1 {best.replace('_', ' ')}, all training labels: {reference[best]:.3f}",
                color=INK_2, fontsize=8)
    ax.set_xscale("log")
    ax.set_xticks(K_VALUES, [str(k) for k in K_VALUES])
    ax.minorticks_off()
    ax.set_ylim(top=1.02)
    ax.set_title(f"Accuracy with k labels per class ({split}; mean ± std over {REPEATS} draws)",
                 loc="left", color=INK, fontsize=11)
    ax.set_xlabel("Labelled samples per class k", color=INK_2)
    ax.set_ylabel(f"{split.capitalize()} accuracy", color=INK_2)
    ax.tick_params(colors=INK_2, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "dataset.parquet")
    parser.add_argument("--splits", type=Path, default=DATA_DIR / "splits.csv")
    parser.add_argument("--features", type=Path, default=Path("artifacts"))
    parser.add_argument("--reference", type=Path, default=Path("artifacts/c-reference"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--seed", type=int, default=SEED)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
