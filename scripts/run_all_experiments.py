#!/usr/bin/env python
"""
Master experiment runner for AdaptiveRAG.
Reproduces all results for the journal paper.

Usage:
    python -m scripts.run_all_experiments --phase 1   # Label generation + features
    python -m scripts.run_all_experiments --phase 2   # Router training (all variants)
    python -m scripts.run_all_experiments --phase 3   # Ablation studies
    python -m scripts.run_all_experiments --phase 4   # End-to-end evaluation
    python -m scripts.run_all_experiments --phase 5   # Generate all figures
    python -m scripts.run_all_experiments --all        # Everything
"""
import argparse
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def phase_1_labels_and_features():
    """Phase 1: Generate labels and extract features."""
    print("\n" + "=" * 70)
    print("  PHASE 1: Label Generation & Feature Extraction")
    print("=" * 70)

    from src.config import EXPERIMENTS_DIR, PROCESSED_DATA_DIR

    # This phase requires OpenAI API calls and significant compute time.
    # It generates training labels by running both RAGs on each query.
    print("\nNOTE: Label generation requires OPENAI_API_KEY and takes hours.")
    print("If labels already exist in data/processed/, this phase will skip them.")
    print("\nTo generate labels manually:")
    print("  python -m src.generate_labels --num-samples 10000 --output training_labels_10k.json")
    print("\nTo extract features from labels:")
    print("  python -m src.features --labels training_labels_10k.json --exp-dir 10k")


def phase_2_router_training():
    """Phase 2: Train all router variants."""
    print("\n" + "=" * 70)
    print("  PHASE 2: Router Training")
    print("=" * 70)

    from src.config import EXPERIMENTS_DIR
    from src.router import train_router, train_sklearn_router, compare_experiments

    # Find available experiment directories with features
    for exp_dir in ["5k", "10k", "15k"]:
        features_path = EXPERIMENTS_DIR / exp_dir / "router_training_features.npy"
        labels_path = EXPERIMENTS_DIR / exp_dir / "router_training_labels.npy"

        if not features_path.exists():
            print(f"\n  Skipping {exp_dir}: no features found at {features_path}")
            continue

        print(f"\n{'='*50}")
        print(f"  Training routers for {exp_dir}")
        print(f"{'='*50}")

        # Standard MLP
        print("\n--- Standard MLP ---")
        train_router(
            features_file=str(features_path),
            labels_file=str(labels_path),
            exp_dir=exp_dir,
        )

        # MLP with SMOTE
        print("\n--- MLP + SMOTE ---")
        train_router(
            features_file=str(features_path),
            labels_file=str(labels_path),
            exp_dir=exp_dir,
            model_name="router_model_smote.pt",
            use_smote=True,
        )

        # MLP with Focal Loss
        print("\n--- MLP + Focal Loss ---")
        train_router(
            features_file=str(features_path),
            labels_file=str(labels_path),
            exp_dir=exp_dir,
            model_name="router_model_focal.pt",
            use_focal_loss=True,
            focal_gamma=2.0,
        )

        # MLP with SMOTE + Focal Loss
        print("\n--- MLP + SMOTE + Focal Loss ---")
        train_router(
            features_file=str(features_path),
            labels_file=str(labels_path),
            exp_dir=exp_dir,
            model_name="router_model_smote_focal.pt",
            use_smote=True,
            use_focal_loss=True,
            focal_gamma=2.0,
        )

        # Sklearn classifiers
        print("\n--- Sklearn Classifiers ---")
        train_sklearn_router(
            features_file=str(features_path),
            labels_file=str(labels_path),
            exp_dir=exp_dir,
        )

        # Comparison
        compare_experiments(exp_dir)


def phase_2b_binary_training():
    """Phase 2b: Train binary routers (VECTOR_SUFFICIENT vs GRAPH_NEEDED)."""
    print("\n" + "=" * 70)
    print("  PHASE 2b: Binary Router Training")
    print("=" * 70)

    from src.config import EXPERIMENTS_DIR
    from src.features import build_binary_labels_from_npy
    from src.router import (
        train_binary_router, train_sklearn_router,
        evaluate_threshold_sweep, compare_experiments,
    )

    for exp_dir in ["5k", "10k", "15k"]:
        features_path = EXPERIMENTS_DIR / exp_dir / "router_training_features.npy"
        labels_path = EXPERIMENTS_DIR / exp_dir / "router_training_labels.npy"
        binary_labels_path = EXPERIMENTS_DIR / exp_dir / "router_binary_labels.npy"

        if not features_path.exists():
            print(f"\n  Skipping {exp_dir}: no features found")
            continue

        print(f"\n{'='*50}")
        print(f"  Binary routers for {exp_dir}")
        print(f"{'='*50}")

        # Step 1: Generate binary labels from 3-class labels
        print("\n--- Generating binary labels ---")
        build_binary_labels_from_npy(str(labels_path), str(binary_labels_path))

        # Step 2: Train binary MLP variants
        print("\n--- Binary MLP (standard) ---")
        train_binary_router(
            features_file=str(features_path),
            labels_file=str(binary_labels_path),
            model_name="router_binary.pt",
            exp_dir=exp_dir,
        )

        print("\n--- Binary MLP + SMOTE ---")
        train_binary_router(
            features_file=str(features_path),
            labels_file=str(binary_labels_path),
            model_name="router_binary_smote.pt",
            exp_dir=exp_dir,
            use_smote=True,
        )

        print("\n--- Binary MLP + Focal Loss ---")
        train_binary_router(
            features_file=str(features_path),
            labels_file=str(binary_labels_path),
            model_name="router_binary_focal.pt",
            exp_dir=exp_dir,
            use_focal_loss=True,
            focal_gamma=2.0,
        )

        print("\n--- Binary MLP + SMOTE + Focal Loss ---")
        train_binary_router(
            features_file=str(features_path),
            labels_file=str(binary_labels_path),
            model_name="router_binary_smote_focal.pt",
            exp_dir=exp_dir,
            use_smote=True,
            use_focal_loss=True,
            focal_gamma=2.0,
        )

        # Step 3: Train binary sklearn classifiers
        print("\n--- Binary Sklearn Classifiers ---")
        train_sklearn_router(
            features_file=str(features_path),
            labels_file=str(binary_labels_path),
            exp_dir=exp_dir,
        )

        # Step 4: Threshold sweep on best binary model
        # Try SMOTE+Focal first, then fallback
        for candidate in [
            "router_binary_smote_focal.pt",
            "router_binary_smote.pt",
            "router_binary.pt",
        ]:
            model_path = EXPERIMENTS_DIR / exp_dir / candidate
            if model_path.exists():
                print(f"\n--- Threshold Sweep ({candidate}) ---")
                evaluate_threshold_sweep(
                    model_path=str(model_path),
                    features_file=str(features_path),
                    labels_file=str(binary_labels_path),
                    exp_dir=exp_dir,
                )
                break

        # Comparison
        compare_experiments(exp_dir)


def phase_3_ablations():
    """Phase 3: Ablation studies."""
    print("\n" + "=" * 70)
    print("  PHASE 3: Ablation Studies")
    print("=" * 70)

    from src.config import EXPERIMENTS_DIR

    # Use 10k as default experiment for ablations
    exp_dir = "10k"
    features_path = EXPERIMENTS_DIR / exp_dir / "router_training_features.npy"
    labels_path = EXPERIMENTS_DIR / exp_dir / "router_training_labels.npy"

    if not features_path.exists():
        # Fallback to 5k
        exp_dir = "5k"
        features_path = EXPERIMENTS_DIR / exp_dir / "router_training_features.npy"
        labels_path = EXPERIMENTS_DIR / exp_dir / "router_training_labels.npy"

    if not features_path.exists():
        print("  No features found for ablation. Run Phase 1 first.")
        return

    # Feature ablation
    print("\n--- Feature Ablation ---")
    from src.ablation_features import run_feature_ablation
    run_feature_ablation(
        features_file=str(features_path),
        labels_file=str(labels_path),
        exp_dir=exp_dir,
    )

    # Architecture ablation — hidden dims
    print("\n--- Architecture Ablation (Hidden Dims) ---")
    from src.ablation_architecture import run_architecture_ablation
    run_architecture_ablation(
        features_file=str(features_path),
        labels_file=str(labels_path),
        exp_dir=exp_dir,
        sweep_type="hidden_dims",
    )

    # Architecture ablation — dropout
    print("\n--- Architecture Ablation (Dropout) ---")
    run_architecture_ablation(
        features_file=str(features_path),
        labels_file=str(labels_path),
        exp_dir=exp_dir,
        sweep_type="dropout",
    )

    # Multi-seed experiment
    print("\n--- Multi-Seed Experiment ---")
    from src.multi_seed_experiment import run_multi_seed
    run_multi_seed(
        features_file=str(features_path),
        labels_file=str(labels_path),
        exp_dir=exp_dir,
    )


def phase_4_evaluation():
    """Phase 4: End-to-end evaluation."""
    print("\n" + "=" * 70)
    print("  PHASE 4: End-to-End Evaluation")
    print("=" * 70)

    print("\nNOTE: End-to-end evaluation requires OPENAI_API_KEY and")
    print("a test dataset in data/processed/.")
    print("\nTo run manually:")
    print("  python -m src.end_to_end_eval \\")
    print("    --test-data validation_samples.json \\")
    print("    --router-model experiments/10k/router_model.pt \\")
    print("    --save-dir 10k")


def phase_5_figures():
    """Phase 5: Generate all paper figures."""
    print("\n" + "=" * 70)
    print("  PHASE 5: Generate Paper Figures")
    print("=" * 70)

    from src.visualize import generate_all_figures
    generate_all_figures()


def phase_6_augmented_training():
    """Phase 6: Train routers on augmented (query + retrieval) features."""
    print("\n" + "=" * 70)
    print("  PHASE 6: Augmented Router Training (409d features)")
    print("=" * 70)

    from src.config import EXPERIMENTS_DIR
    from src.features import build_binary_labels_from_npy
    from src.router import (
        train_binary_router, train_sklearn_router,
        evaluate_threshold_sweep, compare_experiments,
    )
    from src.ablation_features import run_feature_ablation

    for exp_dir in ["5k_augmented", "10k_augmented", "15k_augmented"]:
        features_path = EXPERIMENTS_DIR / exp_dir / "router_training_features.npy"
        labels_path = EXPERIMENTS_DIR / exp_dir / "router_training_labels.npy"

        if not features_path.exists():
            print(f"\n  Skipping {exp_dir}: no features found at {features_path}")
            print(f"  Run scripts/extract_retrieval_features.py first.")
            continue

        print(f"\n{'='*50}")
        print(f"  Training augmented routers for {exp_dir}")
        print(f"{'='*50}")

        # Generate binary labels from 3-class labels
        binary_labels_path = EXPERIMENTS_DIR / exp_dir / "router_binary_labels.npy"
        build_binary_labels_from_npy(str(labels_path), str(binary_labels_path))

        # Train all binary MLP variants
        for variant, kwargs in [
            ("standard", {}),
            ("smote", {"use_smote": True}),
            ("focal", {"use_focal_loss": True, "focal_gamma": 2.0}),
            ("smote_focal", {"use_smote": True, "use_focal_loss": True, "focal_gamma": 2.0}),
        ]:
            model_name = f"router_binary{'_' + variant if variant != 'standard' else ''}.pt"
            print(f"\n--- Binary MLP ({variant}) ---")
            train_binary_router(
                features_file=str(features_path),
                labels_file=str(binary_labels_path),
                model_name=model_name,
                exp_dir=exp_dir,
                **kwargs,
            )

        # Sklearn classifiers
        print("\n--- Binary Sklearn Classifiers ---")
        train_sklearn_router(
            features_file=str(features_path),
            labels_file=str(binary_labels_path),
            exp_dir=exp_dir,
        )

        # Threshold sweep on best binary model
        for candidate in [
            "router_binary_smote_focal.pt",
            "router_binary_smote.pt",
            "router_binary.pt",
        ]:
            model_path = EXPERIMENTS_DIR / exp_dir / candidate
            if model_path.exists():
                print(f"\n--- Threshold Sweep ({candidate}) ---")
                evaluate_threshold_sweep(
                    model_path=str(model_path),
                    features_file=str(features_path),
                    labels_file=str(binary_labels_path),
                    exp_dir=exp_dir,
                )
                break

        # Feature ablation (auto-detects augmented subsets from 409d)
        print("\n--- Feature Ablation (Augmented) ---")
        run_feature_ablation(
            features_file=str(features_path),
            labels_file=str(binary_labels_path),
            exp_dir=exp_dir,
            num_classes=2,
        )

        compare_experiments(exp_dir)


def main():
    parser = argparse.ArgumentParser(description="AdaptiveRAG Master Experiment Runner")
    parser.add_argument("--phase", type=str,
                        choices=["1", "2", "2b", "3", "4", "5", "6"],
                        help="Run a specific phase (use '2b' for binary, '6' for augmented)")
    parser.add_argument("--all", action="store_true", help="Run all phases")

    args = parser.parse_args()

    if args.all:
        phase_1_labels_and_features()
        phase_2_router_training()
        phase_2b_binary_training()
        phase_3_ablations()
        phase_4_evaluation()
        phase_5_figures()
        phase_6_augmented_training()
    elif args.phase == "1":
        phase_1_labels_and_features()
    elif args.phase == "2":
        phase_2_router_training()
    elif args.phase == "2b":
        phase_2b_binary_training()
    elif args.phase == "3":
        phase_3_ablations()
    elif args.phase == "4":
        phase_4_evaluation()
    elif args.phase == "5":
        phase_5_figures()
    elif args.phase == "6":
        phase_6_augmented_training()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
