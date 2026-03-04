"""
SHAP feature importance analysis for the AdaptiveRAG router.

Generates interpretable feature importance plots:
- Beeswarm plot (per-sample SHAP values)
- Bar plot (mean |SHAP| per feature)
- Per-class feature importance
- Feature group contribution summary
"""
import json
import numpy as np
import torch
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import (
    EXPERIMENTS_DIR, PROCESSED_DATA_DIR,
    ROUTER_HIDDEN_DIMS, NUM_CLASSES_BINARY, BINARY_LABEL_NAMES,
)
from .router import RouterMLP
from .features import FeatureExtractor


def get_feature_names(total_dim: int, embedding_dim: int = 384) -> List[str]:
    """
    Build human-readable feature names for the full feature vector.

    Supports 411d (query-only) and 421d (augmented with retrieval).
    """
    names = [f"emb_{i}" for i in range(embedding_dim)]

    # Detect layout
    extra = total_dim - embedding_dim
    if extra in (15, 25):
        # Legacy: 10 complexity + 5 syntactic (+ 10 retrieval)
        complexity_names = [
            "token_count", "entity_count", "q_what", "q_who", "q_when",
            "q_where", "q_why", "q_how", "q_comparison", "bridge_dep",
        ]
        syntactic_names = [
            "dep_depth", "clause_count", "np_count", "verb_count", "avg_token_len",
        ]
    else:
        # New: 22 complexity + 5 syntactic (+ 10 retrieval)
        complexity_names = [
            "token_count", "entity_count", "q_what", "q_who", "q_when",
            "q_where", "q_why", "q_how", "q_comparison", "bridge_dep",
            "q_which", "q_yesno", "estimated_hops", "relational_kw_count",
            "ent_person", "ent_org", "ent_gpe", "ent_date", "ent_other",
            "named_entity_ratio", "temporal_indicator", "superlative_indicator",
        ]
        syntactic_names = [
            "dep_depth", "clause_count", "np_count", "verb_count", "avg_token_len",
        ]

    names.extend(complexity_names)
    names.extend(syntactic_names)

    # Retrieval probe features (if augmented)
    remaining = total_dim - len(names)
    if remaining == 10:
        retrieval_names = [
            "vec_mean_sim", "vec_max_sim", "vec_min_sim",
            "vec_std_sim", "vec_high_conf_frac",
            "graph_entity_coverage", "graph_max_degree_norm",
            "graph_num_matched_norm",
            "comp_high_vec_conf", "comp_high_graph_cov",
        ]
        names.extend(retrieval_names)

    assert len(names) == total_dim, f"Name count {len(names)} != dim {total_dim}"
    return names


def get_feature_groups(total_dim: int, embedding_dim: int = 384) -> Dict[str, List[int]]:
    """Map feature group names to their indices."""
    e = embedding_dim
    extra = total_dim - e

    if extra in (15, 25):
        c = 10
    else:
        c = 22
    s = 5

    groups = {
        "Embedding": list(range(0, e)),
        "Complexity (original)": list(range(e, e + min(c, 10))),
        "Syntactic": list(range(e + c, e + c + s)),
    }

    if c > 10:
        groups["Complexity (new literature)"] = list(range(e + 10, e + c))

    if total_dim > e + c + s:
        groups["Retrieval (vector)"] = list(range(e + c + s, e + c + s + 5))
        groups["Retrieval (graph)"] = list(range(e + c + s + 5, e + c + s + 8))
        groups["Retrieval (comparative)"] = list(range(e + c + s + 8, e + c + s + 10))

    return groups


def load_model_and_data(
    exp_dir: str,
    model_name: str = "router_binary_smote_focal.pt",
    n_background: int = 100,
    n_explain: int = 200,
    seed: int = 42,
) -> Tuple[RouterMLP, np.ndarray, np.ndarray, np.ndarray, List[str], int]:
    """
    Load trained model and validation data for SHAP analysis.

    Returns:
        (model, X_background, X_explain, y_explain, label_names, num_classes)
    """
    exp_path = EXPERIMENTS_DIR / exp_dir
    model_path = exp_path / model_name

    # Load features and labels
    features_path = exp_path / "router_training_features.npy"
    labels_path = exp_path / "router_binary_labels.npy"

    if not labels_path.exists():
        labels_path = exp_path / "router_training_binary_labels.npy"
    if not labels_path.exists():
        labels_path = exp_path / "router_training_labels.npy"

    X = np.load(features_path)
    y = np.load(labels_path)

    input_dim = X.shape[1]
    num_classes = len(np.unique(y))

    # Load model
    device = torch.device("cpu")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    model = RouterMLP(
        input_dim=input_dim,
        hidden_dims=ROUTER_HIDDEN_DIMS,
        num_classes=num_classes,
        dropout=0.0,  # No dropout during inference
    )

    if "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"])
    elif "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    # Train/val split (same seed as training)
    from sklearn.model_selection import train_test_split
    _, X_val, _, y_val = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    # Sample background and explanation sets
    rng = np.random.RandomState(seed)
    n_val = len(X_val)

    bg_idx = rng.choice(n_val, size=min(n_background, n_val), replace=False)
    remaining = np.setdiff1d(np.arange(n_val), bg_idx)
    ex_idx = rng.choice(remaining, size=min(n_explain, len(remaining)), replace=False)

    X_background = X_val[bg_idx].astype(np.float32)
    X_explain = X_val[ex_idx].astype(np.float32)
    y_explain = y_val[ex_idx]

    label_names = BINARY_LABEL_NAMES if num_classes == 2 else ["VECTOR", "GRAPH", "HYBRID"]

    print(f"Model loaded: {model_path} (input_dim={input_dim}, classes={num_classes})")
    print(f"Background: {len(X_background)}, Explain: {len(X_explain)}")

    return model, X_background, X_explain, y_explain, label_names, num_classes


def compute_shap_values(
    model: RouterMLP,
    X_background: np.ndarray,
    X_explain: np.ndarray,
) -> shap.Explanation:
    """Compute SHAP values using DeepExplainer (PyTorch)."""
    bg_tensor = torch.FloatTensor(X_background)
    ex_tensor = torch.FloatTensor(X_explain)

    try:
        explainer = shap.DeepExplainer(model, bg_tensor)
        shap_values = explainer.shap_values(ex_tensor)
    except Exception as e:
        print(f"DeepExplainer failed ({e}), falling back to KernelExplainer...")

        def model_predict(x):
            with torch.no_grad():
                t = torch.FloatTensor(x)
                return torch.softmax(model(t), dim=1).numpy()

        explainer = shap.KernelExplainer(model_predict, X_background)
        shap_values = explainer.shap_values(X_explain, nsamples=200)

    return shap_values


def plot_beeswarm(
    shap_values: np.ndarray,
    X_explain: np.ndarray,
    feature_names: List[str],
    class_idx: int,
    class_name: str,
    save_path: Path,
    max_display: int = 30,
):
    """Generate SHAP beeswarm plot for a single class."""
    # Only show non-embedding features for readability
    embedding_dim = 384
    non_emb_idx = list(range(embedding_dim, len(feature_names)))
    non_emb_names = [feature_names[i] for i in non_emb_idx]

    sv = shap_values[:, non_emb_idx] if shap_values.ndim == 2 else shap_values[:, non_emb_idx]
    xv = X_explain[:, non_emb_idx]

    explanation = shap.Explanation(
        values=sv,
        base_values=np.zeros(len(sv)),
        data=xv,
        feature_names=non_emb_names,
    )

    plt.figure(figsize=(12, 8))
    shap.plots.beeswarm(explanation, max_display=max_display, show=False)
    plt.title(f"SHAP Beeswarm — {class_name}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_bar(
    shap_values: np.ndarray,
    feature_names: List[str],
    class_name: str,
    save_path: Path,
    max_display: int = 30,
):
    """Generate SHAP bar plot (mean |SHAP| per feature)."""
    mean_abs = np.abs(shap_values).mean(axis=0)

    # Non-embedding features
    embedding_dim = 384
    non_emb_idx = list(range(embedding_dim, len(feature_names)))
    non_emb_names = [feature_names[i] for i in non_emb_idx]
    non_emb_importance = mean_abs[non_emb_idx]

    # Also compute aggregate embedding importance
    emb_importance = mean_abs[:embedding_dim].mean()

    # Sort by importance
    sorted_idx = np.argsort(non_emb_importance)[::-1][:max_display]

    plt.figure(figsize=(10, 8))
    names = [non_emb_names[i] for i in sorted_idx]
    values = [non_emb_importance[i] for i in sorted_idx]

    # Add embedding aggregate at the top
    names.insert(0, "embedding (avg)")
    values.insert(0, emb_importance)

    plt.barh(range(len(names)), values[::-1], align="center", color="#1f77b4")
    plt.yticks(range(len(names)), names[::-1])
    plt.xlabel("mean |SHAP value|")
    plt.title(f"Feature Importance — {class_name}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_group_importance(
    shap_values: np.ndarray,
    feature_groups: Dict[str, List[int]],
    class_name: str,
    save_path: Path,
):
    """Plot aggregate SHAP importance by feature group."""
    mean_abs = np.abs(shap_values).mean(axis=0)

    group_importance = {}
    for group_name, indices in feature_groups.items():
        group_importance[group_name] = mean_abs[indices].sum()

    # Sort
    sorted_groups = sorted(group_importance.items(), key=lambda x: x[1], reverse=True)
    names = [g[0] for g in sorted_groups]
    values = [g[1] for g in sorted_groups]

    plt.figure(figsize=(10, 6))
    colors = plt.cm.Set2(np.linspace(0, 1, len(names)))
    plt.barh(range(len(names)), values[::-1], color=colors[::-1])
    plt.yticks(range(len(names)), names[::-1])
    plt.xlabel("Sum of mean |SHAP value|")
    plt.title(f"Feature Group Importance — {class_name}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def run_shap_analysis(
    exp_dir: str = "5k_v2",
    model_name: str = "router_binary_smote_focal.pt",
    n_background: int = 100,
    n_explain: int = 200,
    seed: int = 42,
):
    """
    Full SHAP analysis pipeline.

    Generates plots in experiments/{exp_dir}/figures/.
    """
    print(f"\n{'='*60}")
    print(f"SHAP Feature Importance Analysis")
    print(f"Experiment: {exp_dir}, Model: {model_name}")
    print(f"{'='*60}\n")

    # Load model and data
    model, X_bg, X_ex, y_ex, label_names, num_classes = load_model_and_data(
        exp_dir, model_name, n_background, n_explain, seed
    )

    total_dim = X_bg.shape[1]
    feature_names = get_feature_names(total_dim)
    feature_groups = get_feature_groups(total_dim)

    # Create figures directory
    fig_dir = EXPERIMENTS_DIR / exp_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Compute SHAP values
    print("\nComputing SHAP values...")
    shap_values = compute_shap_values(model, X_bg, X_ex)

    # Handle different SHAP value formats
    if isinstance(shap_values, list):
        # Multi-class: list of arrays, one per class
        shap_arrays = shap_values
    elif shap_values.ndim == 3:
        # Shape (n_samples, n_features, n_classes)
        shap_arrays = [shap_values[:, :, i] for i in range(shap_values.shape[2])]
    else:
        # Binary with single array — class 1 values
        shap_arrays = [shap_values]

    # Generate plots per class
    for cls_idx, sv in enumerate(shap_arrays):
        cls_name = label_names[cls_idx] if cls_idx < len(label_names) else f"Class_{cls_idx}"
        print(f"\nGenerating plots for {cls_name}...")

        plot_beeswarm(
            sv, X_ex, feature_names, cls_idx, cls_name,
            fig_dir / f"shap_beeswarm_{cls_name.lower()}.png"
        )
        plot_bar(
            sv, feature_names, cls_name,
            fig_dir / f"shap_bar_{cls_name.lower()}.png"
        )
        plot_group_importance(
            sv, feature_groups, cls_name,
            fig_dir / f"shap_groups_{cls_name.lower()}.png"
        )

    # Save numerical importance summary
    summary = {}
    for cls_idx, sv in enumerate(shap_arrays):
        cls_name = label_names[cls_idx] if cls_idx < len(label_names) else f"Class_{cls_idx}"
        mean_abs = np.abs(sv).mean(axis=0)

        # Top features (non-embedding)
        non_emb_idx = list(range(384, total_dim))
        non_emb_names = [feature_names[i] for i in non_emb_idx]
        non_emb_importance = mean_abs[non_emb_idx]
        sorted_idx = np.argsort(non_emb_importance)[::-1]

        top_features = [
            {"feature": non_emb_names[i], "mean_abs_shap": float(non_emb_importance[i])}
            for i in sorted_idx
        ]

        # Group importance
        group_imp = {}
        for group_name, indices in feature_groups.items():
            group_imp[group_name] = float(mean_abs[indices].sum())

        summary[cls_name] = {
            "top_features": top_features,
            "group_importance": group_imp,
            "embedding_avg_importance": float(mean_abs[:384].mean()),
            "embedding_total_importance": float(mean_abs[:384].sum()),
        }

    summary_path = fig_dir / "shap_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved: {summary_path}")

    # Print top features
    for cls_name, data in summary.items():
        print(f"\n--- Top 15 features for {cls_name} ---")
        print(f"  Embedding (avg): {data['embedding_avg_importance']:.6f}")
        for feat in data["top_features"][:15]:
            print(f"  {feat['feature']:30s} {feat['mean_abs_shap']:.6f}")
        print(f"\n  Group importance:")
        for g, v in sorted(data["group_importance"].items(), key=lambda x: -x[1]):
            print(f"    {g:35s} {v:.4f}")

    print(f"\nSHAP analysis complete. Figures saved to: {fig_dir}")
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SHAP feature importance analysis")
    parser.add_argument("--exp-dir", default="5k_v2", help="Experiment directory")
    parser.add_argument("--model", default="router_binary_smote_focal.pt", help="Model filename")
    parser.add_argument("--n-background", type=int, default=100, help="Background samples")
    parser.add_argument("--n-explain", type=int, default=200, help="Explanation samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    run_shap_analysis(
        exp_dir=args.exp_dir,
        model_name=args.model,
        n_background=args.n_background,
        n_explain=args.n_explain,
        seed=args.seed,
    )
