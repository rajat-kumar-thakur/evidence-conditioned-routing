"""
Feature ablation study for AdaptiveRAG router.

Trains the router with different feature subsets to identify which features
contribute most to routing accuracy.
"""
import json
from datetime import datetime
from typing import Dict, Any, List
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from .config import EXPERIMENTS_DIR, PROCESSED_DATA_DIR, NUM_CLASSES, BINARY_LABEL_NAMES
from .features import FeatureExtractor
from .router import AdaptiveRouter


FEATURE_SUBSETS = [
    "embedding",
    "complexity",
    "syntactic",
    "embedding+complexity",
    "embedding+syntactic",
    "complexity+syntactic",
    "all",
]

# Extended subsets for augmented experiments (409d features with retrieval probes)
AUGMENTED_FEATURE_SUBSETS = [
    "embedding",
    "complexity",
    "syntactic",
    "retrieval",
    "retrieval_vector",
    "retrieval_graph",
    "embedding+complexity",
    "embedding+syntactic",
    "complexity+syntactic",
    "embedding+retrieval",
    "complexity+syntactic+retrieval",
    "all_query",
    "all",
]


def run_feature_ablation(
    features_file: str = "router_training_features.npy",
    labels_file: str = "router_training_labels.npy",
    exp_dir: str = None,
    seed: int = 42,
    use_smote: bool = False,
    use_focal_loss: bool = False,
    focal_gamma: float = 2.0,
    num_classes: int = NUM_CLASSES,
    subsets: List[str] = None,
) -> Dict[str, Any]:
    """
    Run feature ablation: train router with each feature subset.

    Args:
        subsets: List of subset names to evaluate. If None, auto-detects
                 based on feature dimensions (399d -> FEATURE_SUBSETS,
                 409d -> AUGMENTED_FEATURE_SUBSETS).

    Returns:
        Dict mapping subset name to evaluation metrics.
    """
    # Load full features
    features_path = Path(features_file)
    if not features_path.is_absolute():
        features_path = PROCESSED_DATA_DIR / features_file
    X_full = np.load(features_path)

    labels_path = Path(labels_file)
    if not labels_path.is_absolute():
        labels_path = PROCESSED_DATA_DIR / labels_file
    y = np.load(labels_path)

    # Auto-detect embedding dim: retrieval features sit after 384 + 15 = 399
    embedding_dim = 384
    has_retrieval = X_full.shape[1] > embedding_dim + 15

    if subsets is None:
        subsets = AUGMENTED_FEATURE_SUBSETS if has_retrieval else FEATURE_SUBSETS
    print(f"Feature dim: {X_full.shape[1]} (has_retrieval={has_retrieval})")
    print(f"Evaluating {len(subsets)} subsets")

    base_dir = EXPERIMENTS_DIR / (exp_dir or "ablation_features")
    base_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    for subset_name in subsets:
        print(f"\n{'='*60}")
        print(f"  Feature subset: {subset_name}")
        print(f"{'='*60}")

        X = FeatureExtractor.extract_feature_subset(X_full, subset_name, embedding_dim)
        print(f"  Feature dim: {X.shape[1]}")

        # Train router
        # Save subset features temporarily
        temp_features = base_dir / f"temp_features_{subset_name}.npy"
        temp_labels = base_dir / f"temp_labels_{subset_name}.npy"
        np.save(temp_features, X)
        np.save(temp_labels, y)

        router = AdaptiveRouter()
        model_path = str(base_dir / f"router_{subset_name}.pt")

        try:
            train_output = router.train(
                features_file=str(temp_features),
                labels_file=str(temp_labels),
                save_path=model_path,
                seed=seed,
                use_smote=use_smote,
                use_focal_loss=use_focal_loss,
                focal_gamma=focal_gamma,
                num_classes=num_classes,
            )

            val_eval = train_output["val_eval"]
            report = val_eval["classification_report"]

            class_names = BINARY_LABEL_NAMES if num_classes == 2 else ["VECTOR", "GRAPH", "HYBRID"][:num_classes]
            results[subset_name] = {
                "feature_dim": X.shape[1],
                "val_accuracy": val_eval["accuracy"],
                "macro_f1": report.get("macro avg", {}).get("f1-score", 0),
                "per_class_f1": {
                    cn: report.get(cn, {}).get("f1-score", 0)
                    for cn in class_names
                },
                "epochs_trained": len(train_output["history"]["train_loss"]),
            }
        except Exception as e:
            print(f"  ERROR: {e}")
            results[subset_name] = {"error": str(e)}
        finally:
            # Clean up temp files
            temp_features.unlink(missing_ok=True)
            temp_labels.unlink(missing_ok=True)

    # Print comparison table
    print(f"\n{'='*80}")
    print(f"  FEATURE ABLATION RESULTS")
    print(f"{'='*80}")
    if num_classes == 2:
        header = f"{'Subset':<25} {'Dim':>5} {'Val Acc':>8} {'Macro F1':>9} {'VecSuf':>7} {'GrpNd':>7}"
    else:
        header = f"{'Subset':<25} {'Dim':>5} {'Val Acc':>8} {'Macro F1':>9} {'Vec F1':>7} {'Grp F1':>7} {'Hyb F1':>7}"
    print(header)
    print("-" * len(header))

    class_names = BINARY_LABEL_NAMES if num_classes == 2 else ["VECTOR", "GRAPH", "HYBRID"][:num_classes]
    for name in subsets:
        r = results.get(name, {})
        if "error" in r:
            print(f"{name:<25} ERROR: {r['error']}")
            continue
        pc = r.get("per_class_f1", {})
        line = f"{name:<25} {r.get('feature_dim', 0):>5} "
        line += f"{r.get('val_accuracy', 0):>8.4f} {r.get('macro_f1', 0):>9.4f} "
        line += " ".join(f"{pc.get(cn, 0):>7.3f}" for cn in class_names)
        print(line)

    # Save results
    output = {
        "experiment_at": datetime.now().isoformat(),
        "seed": seed,
        "config": {
            "use_smote": use_smote,
            "use_focal_loss": use_focal_loss,
            "num_classes": num_classes,
        },
        "results": results,
    }

    results_path = base_dir / "feature_ablation_results.json"
    with open(results_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Feature ablation study")
    parser.add_argument("--features", type=str, default="router_training_features.npy")
    parser.add_argument("--labels", type=str, default="router_training_labels.npy")
    parser.add_argument("--exp-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smote", action="store_true")
    parser.add_argument("--focal-loss", action="store_true")
    parser.add_argument("--num-classes", type=int, default=NUM_CLASSES)

    args = parser.parse_args()

    features_file = args.features
    labels_file = args.labels
    if args.exp_dir:
        features_file = str(EXPERIMENTS_DIR / args.exp_dir / features_file)
        labels_file = str(EXPERIMENTS_DIR / args.exp_dir / labels_file)

    run_feature_ablation(
        features_file=features_file,
        labels_file=labels_file,
        exp_dir=args.exp_dir,
        seed=args.seed,
        use_smote=args.smote,
        use_focal_loss=args.focal_loss,
        num_classes=args.num_classes,
    )
