#!/usr/bin/env python
"""
Fine-grained threshold sweep for the binary router (19 points, 0.05-0.95).

Extends the coarse 7-point sweep (experiments/5k_augmented/threshold_sweep.json)
with 19 evenly spaced thresholds. Also computes approximate latency at each
threshold based on the fraction of queries routed to Graph RAG.

Usage:
    python -m scripts.threshold_sweep_fine
    python -m scripts.threshold_sweep_fine --model-path experiments/5k_v2/router_binary_smote_focal.pt
    python -m scripts.threshold_sweep_fine --exp-dir 5k_v2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Project root on sys.path so `from src.…` works when invoked as a script.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import EXPERIMENTS_DIR, BINARY_LABEL_NAMES


# ---------------------------------------------------------------------------
# Router model architecture (must match the checkpoint being loaded)
# ---------------------------------------------------------------------------
class RouterMLP(nn.Module):
    """MLP classifier for binary routing decisions."""

    def __init__(
        self,
        input_dim: int = 411,
        hidden_dims: list = None,
        num_classes: int = 2,
        dropout: float = 0.4,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 32]

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, num_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


# ---------------------------------------------------------------------------
# Core sweep logic
# ---------------------------------------------------------------------------
def load_model(model_path: Path, input_dim: int, device: torch.device) -> RouterMLP:
    """Load a trained RouterMLP from a .pt checkpoint."""
    checkpoint = torch.load(str(model_path), map_location=device, weights_only=False)

    # The checkpoint may store the state dict under different keys.
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
        input_dim = checkpoint.get("input_dim", input_dim)
        hidden_dims = checkpoint.get("hidden_dims", [64, 32])
        num_classes = checkpoint.get("num_classes", 2)
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        hidden_dims = checkpoint.get("hidden_dims", [64, 32])
        num_classes = checkpoint.get("num_classes", 2)
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        hidden_dims = [64, 32]
        num_classes = 2
    else:
        state_dict = checkpoint
        hidden_dims = [64, 32]
        num_classes = 2

    model = RouterMLP(input_dim=input_dim, hidden_dims=hidden_dims, num_classes=num_classes)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def run_sweep(
    model: RouterMLP,
    X_val: np.ndarray,
    y_val: np.ndarray,
    thresholds: list,
    device: torch.device,
) -> list:
    """
    Evaluate the binary router at each threshold on the validation set.

    Returns a list of dicts, one per threshold.
    """
    X_tensor = torch.FloatTensor(X_val).to(device)

    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()

    # p(GRAPH_NEEDED) is column 1
    p_graph = probs[:, 1]

    results = []
    for t in thresholds:
        preds = (p_graph >= t).astype(int)
        acc = accuracy_score(y_val, preds)
        macro_f1 = f1_score(y_val, preds, average="macro", zero_division=0)
        per_class = f1_score(y_val, preds, average=None, zero_division=0)
        pct_graph = float(preds.mean())

        # Approximate latency: linear interpolation between Vector-only (50 ms)
        # and Graph-only (500 ms) based on fraction routed to graph.
        avg_latency_ms = (1.0 - pct_graph) * 50.0 + pct_graph * 500.0

        results.append({
            "threshold": round(t, 4),
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
            "vec_suf_f1": float(per_class[0]) if len(per_class) > 0 else 0.0,
            "grp_nd_f1": float(per_class[1]) if len(per_class) > 1 else 0.0,
            "pct_routed_graph": pct_graph,
            "approx_avg_latency_ms": round(avg_latency_ms, 2),
        })

    return results


# ---------------------------------------------------------------------------
# Pretty-print
# ---------------------------------------------------------------------------
def print_table(results: list, best: dict) -> None:
    """Print a formatted summary table."""
    print(f"\n{'='*90}")
    print(f"  FINE THRESHOLD SWEEP  ({len(results)} points)")
    print(f"{'='*90}")
    header = (
        f"{'Thresh':>7} {'Acc':>8} {'MacroF1':>8} {'VecSuf':>8} "
        f"{'GrpNd':>8} {'%Graph':>8} {'~Lat(ms)':>9}"
    )
    print(header)
    print("-" * len(header))

    for r in results:
        marker = "  <-- best" if r["threshold"] == best["threshold"] else ""
        print(
            f"{r['threshold']:>7.2f} "
            f"{r['accuracy']:>8.4f} "
            f"{r['macro_f1']:>8.4f} "
            f"{r['vec_suf_f1']:>8.4f} "
            f"{r['grp_nd_f1']:>8.4f} "
            f"{r['pct_routed_graph']:>7.1%} "
            f"{r['approx_avg_latency_ms']:>9.1f}"
            f"{marker}"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Fine-grained threshold sweep for binary router (19 points)."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to router .pt checkpoint. Default: experiments/5k_v2/router_binary_smote_focal.pt",
    )
    parser.add_argument(
        "--features-path",
        type=str,
        default=None,
        help="Path to features .npy. Default: experiments/5k_v2/router_training_features.npy",
    )
    parser.add_argument(
        "--labels-path",
        type=str,
        default=None,
        help="Path to labels .npy. Default: experiments/5k_v2/router_training_labels.npy",
    )
    parser.add_argument(
        "--ids-path",
        type=str,
        default=None,
        help="Path to training IDs JSON. Default: experiments/5k_v2/router_training_ids.json",
    )
    parser.add_argument(
        "--exp-dir",
        type=str,
        default="5k_v2",
        help="Experiment directory name under experiments/ (default: 5k_v2).",
    )
    args = parser.parse_args()

    # Resolve paths (use explicit args or derive from --exp-dir)
    exp_base = EXPERIMENTS_DIR / args.exp_dir

    model_path = Path(args.model_path) if args.model_path else exp_base / "router_binary_smote_focal.pt"
    features_path = Path(args.features_path) if args.features_path else exp_base / "router_training_features.npy"
    labels_path = Path(args.labels_path) if args.labels_path else exp_base / "router_training_labels.npy"
    ids_path = Path(args.ids_path) if args.ids_path else exp_base / "router_training_ids.json"
    output_path = exp_base / "threshold_sweep_fine.json"

    # Validate files exist
    for name, path in [("Model", model_path), ("Features", features_path), ("Labels", labels_path)]:
        if not path.exists():
            print(f"ERROR: {name} file not found at {path}")
            sys.exit(1)

    print(f"Model:    {model_path}")
    print(f"Features: {features_path}")
    print(f"Labels:   {labels_path}")
    print(f"IDs:      {ids_path}")
    print(f"Output:   {output_path}")
    print()

    # -----------------------------------------------------------------------
    # Load data
    # -----------------------------------------------------------------------
    features = np.load(str(features_path))
    labels = np.load(str(labels_path))
    input_dim = features.shape[1]

    print(f"Features shape: {features.shape}  (input_dim={input_dim})")
    print(f"Labels shape:   {labels.shape}  unique={np.unique(labels).tolist()}")

    # Use binary labels: if 3-class, collapse GRAPH and HYBRID into GRAPH_NEEDED (1)
    unique_labels = np.unique(labels)
    if len(unique_labels) > 2:
        print("Detected 3-class labels; collapsing to binary (0=VEC_SUF, 1=GRP_ND)...")
        labels = (labels > 0).astype(int)

    # -----------------------------------------------------------------------
    # Train / validation split (same as training: 80/20, seed=42, stratified)
    # -----------------------------------------------------------------------
    _, X_val, _, y_val = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"Validation set:  {X_val.shape[0]} samples  "
          f"(class 0: {(y_val == 0).sum()}, class 1: {(y_val == 1).sum()})")

    # -----------------------------------------------------------------------
    # Load model
    # -----------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = load_model(model_path, input_dim=input_dim, device=device)
    print(f"Model loaded ({sum(p.numel() for p in model.parameters())} parameters)")

    # -----------------------------------------------------------------------
    # Sweep: 0.05 to 0.95 in steps of 0.05  (19 points)
    # -----------------------------------------------------------------------
    thresholds = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05, 0.10, ..., 0.95
    assert len(thresholds) == 19, f"Expected 19 thresholds, got {len(thresholds)}"

    print(f"\nRunning sweep over {len(thresholds)} thresholds: "
          f"{thresholds[0]} to {thresholds[-1]} ...")

    results = run_sweep(model, X_val, y_val, thresholds, device)

    # Best threshold by macro F1
    best = max(results, key=lambda r: r["macro_f1"])
    print_table(results, best)

    # -----------------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------------
    output = {
        "thresholds": results,
        "best_threshold": best["threshold"],
        "best_macro_f1": best["macro_f1"],
        "best_accuracy": best["accuracy"],
        "best_approx_latency_ms": best["approx_avg_latency_ms"],
        "num_thresholds": len(thresholds),
        "num_val_samples": int(X_val.shape[0]),
        "input_dim": input_dim,
        "label_names": BINARY_LABEL_NAMES,
    }

    exp_base.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved to {output_path}")
    print(f"Best threshold: {best['threshold']}  "
          f"(macro_f1={best['macro_f1']:.4f}, acc={best['accuracy']:.4f}, "
          f"~latency={best['approx_avg_latency_ms']:.1f} ms)")
    print("\nDone.")


if __name__ == "__main__":
    main()
