"""
Architecture ablation study for AdaptiveRAG router.

Sweeps over hidden dimensions, dropout rates, and learning rates
to find the optimal MLP configuration.
"""
import json
from datetime import datetime
from typing import Dict, Any, List
from pathlib import Path
from itertools import product

import numpy as np

from .config import EXPERIMENTS_DIR, PROCESSED_DATA_DIR, NUM_CLASSES, BINARY_LABEL_NAMES
from .router import AdaptiveRouter


HIDDEN_DIM_CONFIGS = [
    [32, 16],
    [64, 32],
    [128, 64],
    [256, 128, 64],
    [128],
]

DROPOUT_VALUES = [0.1, 0.2, 0.3, 0.4, 0.5]

LEARNING_RATES = [1e-3, 5e-4, 1e-4, 5e-5]


def run_architecture_ablation(
    features_file: str = "router_training_features.npy",
    labels_file: str = "router_training_labels.npy",
    exp_dir: str = None,
    seed: int = 42,
    sweep_type: str = "hidden_dims",
    use_smote: bool = False,
    use_focal_loss: bool = False,
    focal_gamma: float = 2.0,
    num_classes: int = NUM_CLASSES,
) -> Dict[str, Any]:
    """
    Run architecture ablation study.

    Args:
        sweep_type: One of 'hidden_dims', 'dropout', 'learning_rate', or 'full'.
    """
    base_dir = EXPERIMENTS_DIR / (exp_dir or "ablation_architecture")
    base_dir.mkdir(parents=True, exist_ok=True)

    configs = []
    if sweep_type == "hidden_dims":
        for hd in HIDDEN_DIM_CONFIGS:
            configs.append({"hidden_dims": hd, "dropout": 0.4, "learning_rate": 1e-4})
    elif sweep_type == "dropout":
        for dr in DROPOUT_VALUES:
            configs.append({"hidden_dims": [64, 32], "dropout": dr, "learning_rate": 1e-4})
    elif sweep_type == "learning_rate":
        for lr in LEARNING_RATES:
            configs.append({"hidden_dims": [64, 32], "dropout": 0.4, "learning_rate": lr})
    elif sweep_type == "full":
        # Full grid over hidden dims and dropout (skip LR to reduce combinations)
        for hd, dr in product(HIDDEN_DIM_CONFIGS, DROPOUT_VALUES):
            configs.append({"hidden_dims": hd, "dropout": dr, "learning_rate": 1e-4})
    else:
        raise ValueError(f"Unknown sweep_type: {sweep_type}")

    print(f"Running {len(configs)} configurations for sweep_type='{sweep_type}'")

    results = []

    for i, config in enumerate(configs):
        config_str = f"h={config['hidden_dims']}, d={config['dropout']}, lr={config['learning_rate']}"
        print(f"\n{'='*60}")
        print(f"  Config {i+1}/{len(configs)}: {config_str}")
        print(f"{'='*60}")

        router = AdaptiveRouter()
        model_name = f"router_hd{'_'.join(map(str, config['hidden_dims']))}_d{config['dropout']}_lr{config['learning_rate']}.pt"
        model_path = str(base_dir / model_name)

        try:
            from .config import BATCH_SIZE, NUM_EPOCHS, EARLY_STOPPING_PATIENCE
            train_output = router.train(
                features_file=features_file,
                labels_file=labels_file,
                save_path=model_path,
                seed=seed,
                hidden_dims=config["hidden_dims"],
                dropout=config["dropout"],
                learning_rate=config["learning_rate"],
                use_smote=use_smote,
                use_focal_loss=use_focal_loss,
                focal_gamma=focal_gamma,
                num_classes=num_classes,
            )

            val_eval = train_output["val_eval"]
            report = val_eval["classification_report"]

            entry = {
                **config,
                "val_accuracy": val_eval["accuracy"],
                "macro_f1": report.get("macro avg", {}).get("f1-score", 0),
                "per_class_f1": {
                    cn: report.get(cn, {}).get("f1-score", 0)
                    for cn in (BINARY_LABEL_NAMES if num_classes == 2 else ["VECTOR", "GRAPH", "HYBRID"][:num_classes])
                },
                "epochs_trained": len(train_output["history"]["train_loss"]),
                "params": sum(
                    p.numel() for p in router.model.parameters()
                ) if router.model else 0,
            }
        except Exception as e:
            print(f"  ERROR: {e}")
            entry = {**config, "error": str(e)}

        results.append(entry)

    # Sort by macro F1
    valid_results = [r for r in results if "error" not in r]
    valid_results.sort(key=lambda r: r.get("macro_f1", 0), reverse=True)

    # Print comparison table
    print(f"\n{'='*90}")
    print(f"  ARCHITECTURE ABLATION RESULTS (sorted by Macro F1)")
    print(f"{'='*90}")
    class_names = BINARY_LABEL_NAMES if num_classes == 2 else ["VECTOR", "GRAPH", "HYBRID"][:num_classes]
    class_hdrs = " ".join(f"{cn[:5]:>5}" for cn in class_names)
    header = f"{'Hidden Dims':<20} {'Drop':>5} {'LR':>8} {'Params':>8} {'Val Acc':>8} {'M-F1':>6} {class_hdrs}"
    print(header)
    print("-" * len(header))
    for r in valid_results:
        pc = r.get("per_class_f1", {})
        hd_str = str(r["hidden_dims"])
        class_vals = " ".join(f"{pc.get(cn, 0):>5.3f}" for cn in class_names)
        print(f"{hd_str:<20} {r['dropout']:>5.2f} {r['learning_rate']:>8.1e} "
              f"{r.get('params', 0):>8,} {r.get('val_accuracy', 0):>8.4f} "
              f"{r.get('macro_f1', 0):>6.3f} {class_vals}")

    # Save results
    output = {
        "experiment_at": datetime.now().isoformat(),
        "sweep_type": sweep_type,
        "seed": seed,
        "num_configs": len(configs),
        "results": results,
        "best": valid_results[0] if valid_results else None,
    }

    results_path = base_dir / f"architecture_ablation_{sweep_type}.json"
    with open(results_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Architecture ablation study")
    parser.add_argument("--features", type=str, default="router_training_features.npy")
    parser.add_argument("--labels", type=str, default="router_training_labels.npy")
    parser.add_argument("--exp-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sweep", type=str, default="hidden_dims",
                        choices=["hidden_dims", "dropout", "learning_rate", "full"])
    parser.add_argument("--smote", action="store_true")
    parser.add_argument("--focal-loss", action="store_true")
    parser.add_argument("--num-classes", type=int, default=NUM_CLASSES)

    args = parser.parse_args()

    features_file = args.features
    labels_file = args.labels
    if args.exp_dir:
        features_file = str(EXPERIMENTS_DIR / args.exp_dir / features_file)
        labels_file = str(EXPERIMENTS_DIR / args.exp_dir / labels_file)

    run_architecture_ablation(
        features_file=features_file,
        labels_file=labels_file,
        exp_dir=args.exp_dir,
        seed=args.seed,
        sweep_type=args.sweep,
        use_smote=args.smote,
        use_focal_loss=args.focal_loss,
        num_classes=args.num_classes,
    )
