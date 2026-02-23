"""
Visualization script for AdaptiveRAG paper figures.

Generates all publication-quality figures from experiment results.
Outputs both PDF (for LaTeX) and PNG (for review) to docs/figures/.
"""
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import seaborn as sns

from .config import EXPERIMENTS_DIR, PROJECT_ROOT


FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Consistent style
plt.style.use("seaborn-v0_8-paper")
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "legend.fontsize": 10,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = sns.color_palette("Set2")
METHOD_COLORS = {"VECTOR": PALETTE[0], "GRAPH": PALETTE[1], "HYBRID": PALETTE[2], "UNSURE": PALETTE[7]}


def _save_fig(fig, name: str):
    """Save figure as both PDF and PNG."""
    fig.savefig(FIGURES_DIR / f"{name}.pdf", format="pdf")
    fig.savefig(FIGURES_DIR / f"{name}.png", format="png")
    plt.close(fig)
    print(f"  Saved: {name}.pdf / .png")


def _load_json(path: Path) -> Optional[Dict]:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


# ============================================================
# Figure 1: System Architecture Diagram
# ============================================================
def plot_architecture_diagram():
    """Create AdaptiveRAG system architecture diagram."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, text, color="#4ECDC4", fontsize=10):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                               facecolor=color, edgecolor="black", linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                fontsize=fontsize, fontweight="bold")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))

    # Input
    box(0.2, 2.5, 1.8, 1, "Input\nQuery", color="#FFE66D", fontsize=11)

    # Feature Extractor
    box(2.5, 2.5, 2, 1, "Feature\nExtractor\n(399-dim)", color="#A8D8EA")
    arrow(2.0, 3.0, 2.5, 3.0)

    # Router
    box(5, 2.5, 1.8, 1, "Router\n(MLP)", color="#FF6B6B", fontsize=11)
    arrow(4.5, 3.0, 5.0, 3.0)

    # RAG Methods
    box(7.5, 4.5, 2, 0.8, "Vector RAG", color=PALETTE[0])
    box(7.5, 2.6, 2, 0.8, "Graph RAG", color=PALETTE[1])
    box(7.5, 0.7, 2, 0.8, "Hybrid RAG", color=PALETTE[2])

    arrow(6.8, 3.3, 7.5, 4.9)
    arrow(6.8, 3.0, 7.5, 3.0)
    arrow(6.8, 2.7, 7.5, 1.1)

    # LLM
    box(10, 2.5, 1.5, 1, "LLM\nAnswer", color="#C3F0CA", fontsize=11)
    arrow(9.5, 4.9, 10, 3.3)
    arrow(9.5, 3.0, 10, 3.0)
    arrow(9.5, 1.1, 10, 2.7)

    # Labels
    ax.text(3.5, 1.8, "e(q) + c(q) + s(q)", ha="center", fontsize=9,
            style="italic", color="gray")
    ax.text(6.0, 4.0, "V", fontsize=9, color="gray")
    ax.text(6.0, 2.2, "G", fontsize=9, color="gray")
    ax.text(6.0, 1.5, "H", fontsize=9, color="gray")

    fig.suptitle("AdaptiveRAG System Architecture", fontsize=15, fontweight="bold", y=0.98)
    _save_fig(fig, "architecture_diagram")


# ============================================================
# Figure 2: Class Distribution Across Scales
# ============================================================
def plot_class_distribution():
    """Plot label distribution across 5k, 10k, 15k datasets."""
    scales = ["5k", "10k", "15k"]
    data = {}

    for scale in scales:
        path = EXPERIMENTS_DIR / scale / "training_results.json"
        result = _load_json(path)
        if result:
            dist = result.get("train_label_distribution", {})
            data[scale] = dist

    if not data:
        print("  No training results found. Skipping class distribution plot.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    labels = ["VECTOR", "GRAPH", "HYBRID"]
    x = np.arange(len(data))
    width = 0.25

    for i, label in enumerate(labels):
        values = [data[s].get(label, 0) for s in data.keys()]
        bars = ax.bar(x + i * width, values, width, label=label,
                      color=METHOD_COLORS[label], edgecolor="black", linewidth=0.5)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                    str(val), ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Training Scale")
    ax.set_ylabel("Sample Count")
    ax.set_title("Label Distribution Across Training Scales")
    ax.set_xticks(x + width)
    ax.set_xticklabels(list(data.keys()))
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    _save_fig(fig, "class_distribution")


# ============================================================
# Figure 3: Training Curves (Loss + Accuracy)
# ============================================================
def plot_training_curves():
    """Plot training and validation loss/accuracy curves for all scales."""
    scales = ["5k", "10k", "10k_balanced", "15k"]
    available = {}

    for scale in scales:
        path = EXPERIMENTS_DIR / scale / "training_results.json"
        result = _load_json(path)
        if result and "history" in result:
            available[scale] = result["history"]

    if not available:
        print("  No training history found. Skipping training curves.")
        return

    n = len(available)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 7), squeeze=False)

    for col, (scale, history) in enumerate(available.items()):
        epochs = range(1, len(history["train_loss"]) + 1)

        # Loss subplot
        ax_loss = axes[0][col]
        ax_loss.plot(epochs, history["train_loss"], label="Train", linewidth=1.5)
        ax_loss.plot(epochs, history["val_loss"], label="Val", linewidth=1.5)
        ax_loss.set_title(f"{scale} — Loss")
        ax_loss.set_xlabel("Epoch")
        if col == 0:
            ax_loss.set_ylabel("Loss")
        ax_loss.legend(fontsize=8)
        ax_loss.grid(alpha=0.3)

        # Accuracy subplot
        ax_acc = axes[1][col]
        ax_acc.plot(epochs, history["train_acc"], label="Train", linewidth=1.5)
        ax_acc.plot(epochs, history["val_acc"], label="Val", linewidth=1.5)
        ax_acc.set_title(f"{scale} — Accuracy")
        ax_acc.set_xlabel("Epoch")
        if col == 0:
            ax_acc.set_ylabel("Accuracy")
        ax_acc.legend(fontsize=8)
        ax_acc.grid(alpha=0.3)

    fig.suptitle("Training Curves Across Scales", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_fig(fig, "training_curves")


# ============================================================
# Figure 4: Confusion Matrix Heatmaps
# ============================================================
def plot_confusion_matrices():
    """Plot confusion matrices for validation set across scales."""
    scales = ["5k", "10k", "10k_balanced", "15k"]
    available = {}

    for scale in scales:
        path = EXPERIMENTS_DIR / scale / "training_results.json"
        result = _load_json(path)
        if result and "val_confusion_matrix" in result:
            available[scale] = np.array(result["val_confusion_matrix"])

    if not available:
        print("  No confusion matrices found. Skipping.")
        return

    n = len(available)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.5), squeeze=False)
    labels = ["VEC", "GRP", "HYB"]

    for col, (scale, cm) in enumerate(available.items()):
        ax = axes[0][col]
        # Normalize by row (true labels)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
        sns.heatmap(cm_norm, annot=cm, fmt="d", cmap="Blues",
                    xticklabels=labels[:cm.shape[0]],
                    yticklabels=labels[:cm.shape[0]],
                    ax=ax, cbar=col == n - 1,
                    vmin=0, vmax=1)
        ax.set_title(f"{scale}")
        ax.set_xlabel("Predicted")
        if col == 0:
            ax.set_ylabel("True")

    fig.suptitle("Confusion Matrices (Validation Set)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save_fig(fig, "confusion_matrices")


# ============================================================
# Figure 5: Classifier Comparison (Macro F1)
# ============================================================
def plot_classifier_comparison():
    """Plot grouped bar chart comparing classifiers across scales."""
    scales = ["5k", "10k"]
    all_data = {}

    for scale in scales:
        path = EXPERIMENTS_DIR / scale / "comparison.json"
        data = _load_json(path)
        if data and "ranked_methods" in data:
            all_data[scale] = data["ranked_methods"]

    if not all_data:
        print("  No comparison data found. Skipping.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    # Collect all unique method names
    all_methods = set()
    for rows in all_data.values():
        for r in rows:
            all_methods.add(r["method"])
    methods = sorted(all_methods)

    x = np.arange(len(methods))
    width = 0.35
    offsets = np.linspace(-width/2, width/2, len(all_data))

    for i, (scale, rows) in enumerate(all_data.items()):
        method_f1 = {r["method"]: r.get("val_macro_f1", 0) for r in rows}
        values = [method_f1.get(m, 0) for m in methods]
        ax.bar(x + offsets[i], values, width / len(all_data), label=scale,
               edgecolor="black", linewidth=0.5)

    ax.set_xlabel("Classifier")
    ax.set_ylabel("Macro F1")
    ax.set_title("Classifier Comparison (Macro F1)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(y=0.333, color="red", linestyle="--", alpha=0.5, label="Random baseline")

    _save_fig(fig, "classifier_comparison")


# ============================================================
# Figure 6: Performance vs Data Scale
# ============================================================
def plot_performance_vs_scale():
    """Line plot of val accuracy and macro F1 vs training set size."""
    scales = {"5k": 3722, "10k": 7326, "15k": 10757}
    accs = []
    f1s = []
    sizes = []

    for scale, size in scales.items():
        path = EXPERIMENTS_DIR / scale / "training_results.json"
        result = _load_json(path)
        if result:
            report = result.get("val_classification_report", {})
            accs.append(result.get("best_val_acc", 0))
            f1s.append(report.get("macro avg", {}).get("f1-score", 0))
            sizes.append(size)

    if not sizes:
        print("  No data for scale analysis. Skipping.")
        return

    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax2 = ax1.twinx()

    line1 = ax1.plot(sizes, accs, "o-", color=PALETTE[0], label="Val Accuracy",
                     linewidth=2, markersize=8)
    line2 = ax2.plot(sizes, f1s, "s--", color=PALETTE[1], label="Macro F1",
                     linewidth=2, markersize=8)

    ax1.set_xlabel("Training Samples")
    ax1.set_ylabel("Validation Accuracy", color=PALETTE[0])
    ax2.set_ylabel("Macro F1", color=PALETTE[1])
    ax1.set_title("Performance vs Training Scale")

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="best")
    ax1.grid(alpha=0.3)

    _save_fig(fig, "performance_vs_scale")


# ============================================================
# Figure 7: Feature Ablation Results
# ============================================================
def plot_feature_ablation():
    """Bar chart of feature ablation results."""
    # Look for feature ablation results
    for exp in ["ablation_features", "5k", "10k", "15k"]:
        path = EXPERIMENTS_DIR / exp / "feature_ablation_results.json"
        data = _load_json(path)
        if data and "results" in data:
            break
    else:
        print("  No feature ablation results found. Skipping.")
        return

    results = data["results"]
    subsets = list(results.keys())
    f1s = [results[s].get("macro_f1", 0) for s in subsets]
    accs = [results[s].get("val_accuracy", 0) for s in subsets]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(subsets))
    width = 0.35

    ax.bar(x - width/2, f1s, width, label="Macro F1", color=PALETTE[1],
           edgecolor="black", linewidth=0.5)
    ax.bar(x + width/2, accs, width, label="Val Accuracy", color=PALETTE[0],
           edgecolor="black", linewidth=0.5)

    ax.set_xlabel("Feature Subset")
    ax.set_ylabel("Score")
    ax.set_title("Feature Ablation Study")
    ax.set_xticks(x)
    ax.set_xticklabels(subsets, rotation=20, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(y=0.333, color="red", linestyle="--", alpha=0.5)

    _save_fig(fig, "feature_ablation")


# ============================================================
# Figure 8: End-to-End Comparison
# ============================================================
def plot_end_to_end_comparison():
    """Bar chart of end-to-end F1 across all methods."""
    # Search for end-to-end results
    for exp in sorted(EXPERIMENTS_DIR.iterdir()):
        path = exp / "end_to_end" / "end_to_end_summary.json"
        data = _load_json(path)
        if data and "results" in data:
            break
    else:
        print("  No end-to-end results found. Skipping.")
        return

    results = data["results"]
    methods = list(results.keys())
    f1s = [results[m].get("avg_f1", 0) for m in methods]

    # Sort by F1
    sorted_pairs = sorted(zip(methods, f1s), key=lambda x: x[1], reverse=True)
    methods, f1s = zip(*sorted_pairs)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [PALETTE[2] if "Adaptive" in m else PALETTE[0] if "Vector" in m
              else PALETTE[1] if "Graph" in m else PALETTE[3] for m in methods]

    bars = ax.barh(range(len(methods)), f1s, color=colors,
                   edgecolor="black", linewidth=0.5)

    for bar, val in zip(bars, f1s):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=10)

    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods)
    ax.set_xlabel("Average F1 Score")
    ax.set_title("End-to-End Evaluation: All Methods")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)

    _save_fig(fig, "end_to_end_comparison")


# ============================================================
# Figure 9: Latency-Accuracy Pareto Frontier
# ============================================================
def plot_latency_accuracy():
    """Scatter plot of latency vs F1 for all methods."""
    for exp in sorted(EXPERIMENTS_DIR.iterdir()):
        path = exp / "end_to_end" / "end_to_end_summary.json"
        data = _load_json(path)
        if data and "results" in data:
            break
    else:
        print("  No end-to-end results for latency plot. Skipping.")
        return

    results = data["results"]
    fig, ax = plt.subplots(figsize=(8, 6))

    for method, r in results.items():
        f1 = r.get("avg_f1", 0)
        latency = r.get("avg_total_ms", 0)
        if latency == 0 and f1 == 0:
            continue

        color = PALETTE[2] if "Adaptive" in method else PALETTE[0] if "Vector" in method \
            else PALETTE[1] if "Graph" in method else PALETTE[3]
        marker = "*" if "Adaptive" in method else "o"
        size = 200 if "Adaptive" in method else 100

        ax.scatter(latency, f1, s=size, color=color, marker=marker,
                   edgecolors="black", linewidth=0.5, zorder=5)
        ax.annotate(method, (latency, f1), fontsize=8,
                    xytext=(5, 5), textcoords="offset points")

    ax.set_xlabel("Average Latency (ms)")
    ax.set_ylabel("Average F1 Score")
    ax.set_title("Latency vs Accuracy Trade-off")
    ax.grid(alpha=0.3)

    _save_fig(fig, "latency_accuracy_pareto")


# ============================================================
# Figure 10: Routing Decision Distribution
# ============================================================
def plot_routing_distribution():
    """Stacked bar chart showing % of queries routed to each method."""
    for exp in sorted(EXPERIMENTS_DIR.iterdir()):
        path = exp / "end_to_end" / "end_to_end_summary.json"
        data = _load_json(path)
        if data and "results" in data:
            break
    else:
        print("  No routing distribution data. Skipping.")
        return

    results = data["results"]
    routers = {}
    for method, r in results.items():
        pcts = r.get("routing_pcts", {})
        if pcts:
            routers[method] = pcts

    if not routers:
        print("  No routing methods with distribution data. Skipping.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    methods_list = list(routers.keys())
    vec_pcts = [routers[m].get("VECTOR", 0) for m in methods_list]
    grp_pcts = [routers[m].get("GRAPH", 0) for m in methods_list]
    hyb_pcts = [routers[m].get("HYBRID", 0) for m in methods_list]

    x = np.arange(len(methods_list))
    ax.bar(x, vec_pcts, label="VECTOR", color=METHOD_COLORS["VECTOR"],
           edgecolor="black", linewidth=0.5)
    ax.bar(x, grp_pcts, bottom=vec_pcts, label="GRAPH",
           color=METHOD_COLORS["GRAPH"], edgecolor="black", linewidth=0.5)
    bottom2 = [v + g for v, g in zip(vec_pcts, grp_pcts)]
    ax.bar(x, hyb_pcts, bottom=bottom2, label="HYBRID",
           color=METHOD_COLORS["HYBRID"], edgecolor="black", linewidth=0.5)

    ax.set_xlabel("Routing Method")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Routing Decision Distribution")
    ax.set_xticks(x)
    ax.set_xticklabels(methods_list, rotation=20, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    _save_fig(fig, "routing_distribution")


# ============================================================
# Main: Generate All Figures
# ============================================================
def generate_all_figures():
    """Generate all paper figures."""
    print("=" * 60)
    print("  Generating AdaptiveRAG Paper Figures")
    print("=" * 60)
    print(f"Output directory: {FIGURES_DIR}\n")

    generators = [
        ("Architecture Diagram", plot_architecture_diagram),
        ("Class Distribution", plot_class_distribution),
        ("Training Curves", plot_training_curves),
        ("Confusion Matrices", plot_confusion_matrices),
        ("Classifier Comparison", plot_classifier_comparison),
        ("Performance vs Scale", plot_performance_vs_scale),
        ("Feature Ablation", plot_feature_ablation),
        ("End-to-End Comparison", plot_end_to_end_comparison),
        ("Latency-Accuracy Pareto", plot_latency_accuracy),
        ("Routing Distribution", plot_routing_distribution),
    ]

    for name, fn in generators:
        print(f"\n[{name}]")
        try:
            fn()
        except Exception as e:
            print(f"  ERROR: {e}")

    print(f"\n{'='*60}")
    print(f"  Done! Figures saved to {FIGURES_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    generate_all_figures()
