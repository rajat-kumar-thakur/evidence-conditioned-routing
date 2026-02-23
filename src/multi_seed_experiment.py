"""
Multi-seed experiment runner for statistical significance.

Trains the router N times with different random seeds and computes
mean +/- std for all metrics. Results are suitable for journal reporting.
"""
import json
from datetime import datetime
from typing import Dict, Any, List, Optional
from pathlib import Path

import numpy as np

from .config import EXPERIMENTS_DIR, PROCESSED_DATA_DIR, NUM_CLASSES, BINARY_LABEL_NAMES
from .router import AdaptiveRouter, RouterMLP, ROUTER_HIDDEN_DIMS


DEFAULT_SEEDS = [42, 123, 456, 789, 1024]


def run_multi_seed(
    features_file: str = "router_training_features.npy",
    labels_file: str = "router_training_labels.npy",
    exp_dir: str = None,
    seeds: List[int] = None,
    use_smote: bool = False,
    use_focal_loss: bool = False,
    focal_gamma: float = 2.0,
    balance: bool = False,
    oversample: bool = False,
    num_classes: int = NUM_CLASSES,
    hidden_dims: list = None,
    dropout: float = 0.4,
) -> Dict[str, Any]:
    """
    Train the router with multiple seeds and aggregate results.

    Returns:
        Dict with per-seed results and aggregated statistics.
    """
    if seeds is None:
        seeds = DEFAULT_SEEDS

    base_dir = EXPERIMENTS_DIR / (exp_dir or "multi_seed")
    base_dir.mkdir(parents=True, exist_ok=True)

    all_val_accs = []
    all_macro_f1s = []
    all_per_class_f1 = {i: [] for i in range(num_classes)}
    per_seed_results = {}

    for i, seed in enumerate(seeds):
        print(f"\n{'#'*60}")
        print(f"  Seed {seed} ({i+1}/{len(seeds)})")
        print(f"{'#'*60}")

        router = AdaptiveRouter()
        model_path = str(base_dir / f"router_seed_{seed}.pt")

        train_output = router.train(
            features_file=features_file,
            labels_file=labels_file,
            save_path=model_path,
            balance=balance,
            oversample=oversample,
            use_smote=use_smote,
            use_focal_loss=use_focal_loss,
            focal_gamma=focal_gamma,
            seed=seed,
            num_classes=num_classes,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )

        val_eval = train_output["val_eval"]
        val_acc = val_eval["accuracy"]
        report = val_eval["classification_report"]
        macro_f1 = report.get("macro avg", {}).get("f1-score", 0)

        all_val_accs.append(val_acc)
        all_macro_f1s.append(macro_f1)

        label_names = BINARY_LABEL_NAMES if num_classes == 2 else ["VECTOR", "GRAPH", "HYBRID"][:num_classes]
        for cls_idx, cls_name in enumerate(label_names):
            cls_f1 = report.get(cls_name, {}).get("f1-score", 0)
            all_per_class_f1[cls_idx].append(cls_f1)

        per_seed_results[seed] = {
            "val_accuracy": val_acc,
            "macro_f1": macro_f1,
            "per_class_f1": {
                cls_name: report.get(cls_name, {}).get("f1-score", 0)
                for cls_name in label_names
            },
            "epochs_trained": len(train_output["history"]["train_loss"]),
        }

    # Aggregate statistics
    acc_arr = np.array(all_val_accs)
    f1_arr = np.array(all_macro_f1s)

    aggregated = {
        "val_accuracy": {
            "mean": float(acc_arr.mean()),
            "std": float(acc_arr.std()),
            "min": float(acc_arr.min()),
            "max": float(acc_arr.max()),
        },
        "macro_f1": {
            "mean": float(f1_arr.mean()),
            "std": float(f1_arr.std()),
            "min": float(f1_arr.min()),
            "max": float(f1_arr.max()),
        },
        "per_class_f1": {},
    }

    label_names = ["VECTOR", "GRAPH", "HYBRID"][:num_classes]
    for cls_idx, cls_name in enumerate(label_names):
        cls_arr = np.array(all_per_class_f1[cls_idx])
        aggregated["per_class_f1"][cls_name] = {
            "mean": float(cls_arr.mean()),
            "std": float(cls_arr.std()),
        }

    # Print summary
    print(f"\n{'='*60}")
    print(f"  MULTI-SEED SUMMARY ({len(seeds)} seeds)")
    print(f"{'='*60}")
    print(f"Val Accuracy: {acc_arr.mean():.4f} +/- {acc_arr.std():.4f}")
    print(f"Macro F1:     {f1_arr.mean():.4f} +/- {f1_arr.std():.4f}")
    for cls_name, stats in aggregated["per_class_f1"].items():
        print(f"  {cls_name} F1: {stats['mean']:.4f} +/- {stats['std']:.4f}")

    # Save results
    output = {
        "experiment_at": datetime.now().isoformat(),
        "seeds": seeds,
        "config": {
            "use_smote": use_smote,
            "use_focal_loss": use_focal_loss,
            "focal_gamma": focal_gamma,
            "balance": balance,
            "oversample": oversample,
            "num_classes": num_classes,
            "hidden_dims": hidden_dims or ROUTER_HIDDEN_DIMS,
            "dropout": dropout,
        },
        "aggregated": aggregated,
        "per_seed": per_seed_results,
    }

    results_path = base_dir / "multi_seed_results.json"
    with open(results_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run multi-seed experiments")
    parser.add_argument("--features", type=str, default="router_training_features.npy")
    parser.add_argument("--labels", type=str, default="router_training_labels.npy")
    parser.add_argument("--exp-dir", type=str, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--smote", action="store_true")
    parser.add_argument("--focal-loss", action="store_true")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--balance", action="store_true")
    parser.add_argument("--oversample", action="store_true")
    parser.add_argument("--num-classes", type=int, default=NUM_CLASSES)
    parser.add_argument("--dropout", type=float, default=0.4)

    args = parser.parse_args()

    features_file = args.features
    labels_file = args.labels
    if args.exp_dir:
        features_file = str(EXPERIMENTS_DIR / args.exp_dir / features_file)
        labels_file = str(EXPERIMENTS_DIR / args.exp_dir / labels_file)

    run_multi_seed(
        features_file=features_file,
        labels_file=labels_file,
        exp_dir=args.exp_dir,
        seeds=args.seeds,
        use_smote=args.smote,
        use_focal_loss=args.focal_loss,
        focal_gamma=args.focal_gamma,
        balance=args.balance,
        oversample=args.oversample,
        num_classes=args.num_classes,
        dropout=args.dropout,
    )
