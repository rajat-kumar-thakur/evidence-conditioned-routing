#!/usr/bin/env python
"""
Run end-to-end evaluation on held-out test set.
This script produces the main results table for the paper.

Usage:
    python -m scripts.run_test_eval --exp-dir 10k
    python -m scripts.run_test_eval --exp-dir 10k --skip-llm  # Fast retrieval-only
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import EXPERIMENTS_DIR, PROCESSED_DATA_DIR
from src.end_to_end_eval import run_full_evaluation


def main():
    parser = argparse.ArgumentParser(description="Run test evaluation for paper")
    parser.add_argument("--exp-dir", type=str, required=True,
                        help="Experiment dir (e.g., '10k')")
    parser.add_argument("--test-data", type=str, default="validation_samples.json",
                        help="Test data file in data/processed/")
    parser.add_argument("--skip-llm", action="store_true",
                        help="Use retrieval-only mode (fast)")
    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()

    exp_dir = args.exp_dir
    base = EXPERIMENTS_DIR / exp_dir

    # Find best router model
    router_path = None
    for candidate in [
        "router_model_smote_focal.pt",
        "router_model_smote.pt",
        "router_model_focal.pt",
        "router_model.pt",
    ]:
        p = base / candidate
        if p.exists():
            router_path = str(p)
            print(f"Using classification router: {p}")
            break

    # Find regression router
    regression_path = None
    p = base / "regression_router.pt"
    if p.exists():
        regression_path = str(p)
        print(f"Using regression router: {p}")

    # Oracle labels file
    oracle_labels = None
    for candidate in [
        f"training_labels_{exp_dir}.json",
        "training_labels.json",
    ]:
        if (PROCESSED_DATA_DIR / candidate).exists():
            oracle_labels = candidate
            break

    results = run_full_evaluation(
        test_data_file=args.test_data,
        router_model_path=router_path,
        regression_model_path=regression_path,
        skip_llm=args.skip_llm,
        limit=args.limit,
        save_dir=str(base / "end_to_end"),
        oracle_labels_file=oracle_labels,
    )

    print("\nDone! Results saved to:")
    print(f"  {base / 'end_to_end' / 'end_to_end_summary.json'}")


if __name__ == "__main__":
    main()
