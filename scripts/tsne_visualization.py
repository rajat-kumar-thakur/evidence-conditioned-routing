#!/usr/bin/env python
"""
t-SNE 2D visualization of 411-dimensional router features, colored by class label.

Produces a publication-quality scatter plot showing the intrinsic separability
ceiling of the feature space, along with a PGFPlots-compatible CSV for direct
inclusion in the LaTeX journal paper.

Usage:
    python -m scripts.tsne_visualization
    python -m scripts.tsne_visualization --exp-dir experiments/5k_v2
"""
import argparse
import json
import sys
import os
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Matplotlib publication-quality defaults (set before any pyplot import)
# ---------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "text.usetex": False,
})


from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CLASS_NAMES = {0: "VECTOR_SUFFICIENT", 1: "GRAPH_NEEDED"}
CLASS_COLORS = {0: "#1f77b4", 1: "#d62728"}          # blue / red
MAX_SAMPLES_TSNE = 3000
RANDOM_STATE = 42


def load_data(exp_dir: Path):
    """Load feature matrix and label vector from the experiment directory."""
    features_path = exp_dir / "router_training_features.npy"
    labels_path = exp_dir / "router_training_labels.npy"

    features = np.load(str(features_path))
    labels = np.load(str(labels_path))

    # Collapse 3-class labels to binary if needed (0=VECTOR, 1+=GRAPH_NEEDED)
    unique = set(np.unique(labels).tolist())
    if unique - {0, 1}:
        print(f"Collapsing {len(unique)}-class labels to binary")
        labels = (labels > 0).astype(int)

    print(f"Loaded features : {features.shape}")
    print(f"Loaded labels   : {labels.shape}  "
          f"(0={np.sum(labels == 0)}, 1={np.sum(labels == 1)})")
    return features, labels


def subsample(features: np.ndarray, labels: np.ndarray, max_n: int):
    """Stratified subsample to keep t-SNE tractable while preserving class proportions."""
    if len(features) <= max_n:
        return features, labels

    from sklearn.model_selection import train_test_split
    _, features_sub, _, labels_sub = train_test_split(
        features, labels, test_size=max_n / len(features),
        random_state=RANDOM_STATE, stratify=labels,
    )
    print(f"Subsampled {len(features)} -> {len(features_sub)} (stratified) for t-SNE")
    return features_sub, labels_sub


def run_tsne(features: np.ndarray):
    """Standardize features and run t-SNE, returning 2D coordinates."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    # sklearn >= 1.6 renamed n_iter to max_iter
    import inspect
    tsne_params = inspect.signature(TSNE.__init__).parameters
    iter_key = "max_iter" if "max_iter" in tsne_params else "n_iter"
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        random_state=RANDOM_STATE,
        init="pca",
        learning_rate="auto",
        **{iter_key: 1000},
    )
    coords = tsne.fit_transform(X_scaled)
    print(f"t-SNE complete: KL divergence = {tsne.kl_divergence_:.4f}")
    return coords


def compute_centroids(coords: np.ndarray, labels: np.ndarray):
    """Return per-class centroids as a dict {label: (cx, cy)}."""
    centroids = {}
    for lbl in np.unique(labels):
        mask = labels == lbl
        centroids[int(lbl)] = (
            float(np.mean(coords[mask, 0])),
            float(np.mean(coords[mask, 1])),
        )
    return centroids


def make_plot(coords, labels, sil_score, centroids, out_pdf, out_png):
    """Create and save the t-SNE scatter plot."""
    fig, ax = plt.subplots(figsize=(6, 5))

    for lbl in sorted(np.unique(labels)):
        mask = labels == lbl
        count = int(np.sum(mask))
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            c=CLASS_COLORS[lbl],
            label=f"{CLASS_NAMES[lbl]} (n={count})",
            alpha=0.4,
            s=8,
            edgecolors="none",
            rasterized=True,
        )

    # Draw class centroids
    for lbl, (cx, cy) in centroids.items():
        ax.scatter(
            cx, cy,
            marker="X",
            s=120,
            c=CLASS_COLORS[lbl],
            edgecolors="black",
            linewidths=0.8,
            zorder=5,
        )

    ax.set_title(
        f"t-SNE Visualization of Router Features (Silhouette = {sil_score:.4f})"
    )
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.legend(loc="best", framealpha=0.9)

    # Annotate silhouette score in the lower-right corner
    ax.annotate(
        f"Silhouette = {sil_score:.4f}",
        xy=(0.98, 0.02),
        xycoords="axes fraction",
        ha="right",
        va="bottom",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
    )

    fig.tight_layout()
    fig.savefig(str(out_pdf), format="pdf")
    fig.savefig(str(out_png), format="png")
    plt.close(fig)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")


def save_pgfplots_csv(coords, labels, out_csv):
    """Write a PGFPlots-compatible CSV (x, y, label) for LaTeX inclusion."""
    with open(str(out_csv), "w") as f:
        f.write("x,y,label\n")
        for i in range(len(labels)):
            f.write(f"{coords[i, 0]:.6f},{coords[i, 1]:.6f},{int(labels[i])}\n")
    print(f"Saved: {out_csv}")


def save_coordinates_json(coords, labels, centroids, sil_score, out_json):
    """Persist t-SNE coordinates plus metadata for downstream use."""
    payload = {
        "silhouette_score": float(sil_score),
        "centroids": {CLASS_NAMES[k]: v for k, v in centroids.items()},
        "n_samples": int(len(labels)),
        "class_counts": {
            CLASS_NAMES[int(lbl)]: int(np.sum(labels == lbl))
            for lbl in np.unique(labels)
        },
        "coordinates": [
            {"x": float(coords[i, 0]),
             "y": float(coords[i, 1]),
             "label": int(labels[i])}
            for i in range(len(labels))
        ],
    }
    with open(str(out_json), "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved: {out_json}")


def main():
    parser = argparse.ArgumentParser(
        description="t-SNE visualization of router training features"
    )
    parser.add_argument(
        "--exp-dir",
        type=str,
        default="experiments/5k_v2",
        help="Path to experiment directory (default: experiments/5k_v2)",
    )
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    figures_dir = exp_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load & prepare ----
    features, labels = load_data(exp_dir)
    features, labels = subsample(features, labels, MAX_SAMPLES_TSNE)

    # ---- t-SNE ----
    coords = run_tsne(features)

    # ---- Metrics ----
    sil_score = silhouette_score(features, labels)
    print(f"Silhouette score (original 411-d): {sil_score:.4f}")

    centroids = compute_centroids(coords, labels)
    for lbl, (cx, cy) in centroids.items():
        print(f"  Centroid {CLASS_NAMES[lbl]}: ({cx:.2f}, {cy:.2f})")

    # ---- Output paths ----
    out_pdf = figures_dir / "tsne_features.pdf"
    out_png = figures_dir / "tsne_features.png"
    out_csv = figures_dir / "tsne_data.csv"
    out_json = exp_dir / "tsne_coordinates.json"

    # ---- Save everything ----
    make_plot(coords, labels, sil_score, centroids, out_pdf, out_png)
    save_pgfplots_csv(coords, labels, out_csv)
    save_coordinates_json(coords, labels, centroids, sil_score, out_json)

    print("\nDone.")


if __name__ == "__main__":
    main()
