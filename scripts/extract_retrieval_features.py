#!/usr/bin/env python
"""
Extract retrieval-stage features and create augmented feature arrays.

Recovers query text from training IDs, loads pre-built RAG indices,
extracts 10d retrieval features, and saves augmented 409d feature arrays.

Usage:
    python -m scripts.extract_retrieval_features --exp-dir 5k --num-samples 5000
    python -m scripts.extract_retrieval_features --exp-dir 10k --num-samples 10000
    python -m scripts.extract_retrieval_features --exp-dir 15k --num-samples 15000
"""
import argparse
import json
import sys
import os
import random
import shutil

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import EXPERIMENTS_DIR, EMBEDDINGS_DIR
from src.data_loader import load_hotpotqa
from src.vector_rag import VectorRAG
from src.graph_rag import GraphRAG
from src.retrieval_features import (
    RetrievalFeatureExtractor, augment_features,
    load_graph_cache, RETRIEVAL_FEATURE_DIM,
)


def recover_queries(
    ids_json_path: str, num_samples: int, split: str = "train"
) -> tuple:
    """
    Recover query text for training IDs by reloading dataset with same shuffle.

    Returns:
        (id_to_question dict, training_ids list)
    """
    with open(ids_json_path, "r") as f:
        training_ids = json.load(f)

    print(f"Loaded {len(training_ids)} training IDs")

    # Reload the same dataset with same parameters
    samples = load_hotpotqa(split=split, num_samples=num_samples)
    random.seed(42)
    random.shuffle(samples)

    # Build ID -> question mapping
    id_to_question = {s["id"]: s["question"] for s in samples}

    # Verify all training IDs are present
    missing = [tid for tid in training_ids if tid not in id_to_question]
    if missing:
        print(f"WARNING: {len(missing)}/{len(training_ids)} training IDs "
              f"not found in dataset!")
    else:
        print(f"All {len(training_ids)} IDs matched successfully")

    return id_to_question, training_ids


def main():
    parser = argparse.ArgumentParser(
        description="Extract retrieval features and create augmented arrays"
    )
    parser.add_argument("--exp-dir", required=True,
                        help="Base experiment directory, e.g. '5k', '10k', '15k'")
    parser.add_argument("--num-samples", type=int, required=True,
                        help="Must match original label generation (e.g. 5000)")
    parser.add_argument("--split", default="train",
                        help="Dataset split (default: train)")
    parser.add_argument("--batch-save", type=int, default=500,
                        help="Save checkpoint every N queries")
    args = parser.parse_args()

    base_exp = EXPERIMENTS_DIR / args.exp_dir
    aug_exp = EXPERIMENTS_DIR / f"{args.exp_dir}_augmented"
    aug_exp.mkdir(parents=True, exist_ok=True)

    # --- Step 1: Load existing features and labels ---
    base_features = np.load(base_exp / "router_training_features.npy")
    base_labels = np.load(base_exp / "router_training_labels.npy")
    ids_path = str(base_exp / "router_training_ids.json")
    print(f"Base features: {base_features.shape}")
    print(f"Base labels: {base_labels.shape}")

    # --- Step 2: Recover query text ---
    id_to_question, training_ids = recover_queries(
        ids_path, args.num_samples, args.split
    )
    queries = [id_to_question[tid] for tid in training_ids]
    print(f"Recovered {len(queries)} queries")

    # --- Step 3: Load RAG indices ---
    collection_name = f"hotpotqa_{args.num_samples}"
    graph_cache_path = str(
        EMBEDDINGS_DIR / f"graph_cache_{collection_name}.pkl"
    )

    print("\nLoading Vector RAG index...")
    vector_rag = VectorRAG(collection_name=collection_name)
    chunk_count = vector_rag.collection.count()
    assert chunk_count > 0, (
        f"Vector index empty! Run: "
        f"python -m scripts.build_rag_indices --num-samples {args.num_samples}"
    )
    print(f"Vector index loaded: {chunk_count} chunks")

    print("Loading Graph RAG index...")
    graph_rag = GraphRAG(use_spacy=True)
    loaded = load_graph_cache(graph_rag, graph_cache_path)
    assert loaded, (
        f"Graph cache not found at {graph_cache_path}! Run: "
        f"python -m scripts.build_rag_indices --num-samples {args.num_samples}"
    )

    # --- Step 4: Extract retrieval features ---
    extractor = RetrievalFeatureExtractor(vector_rag, graph_rag)

    checkpoint_path = aug_exp / "retrieval_features_checkpoint.npy"
    start_idx = 0

    if checkpoint_path.exists():
        partial = np.load(checkpoint_path)
        start_idx = partial.shape[0]
        print(f"Resuming from checkpoint: {start_idx}/{len(queries)} done")
        retrieval_features = np.zeros(
            (len(queries), RETRIEVAL_FEATURE_DIM), dtype=np.float32
        )
        retrieval_features[:start_idx] = partial
    else:
        retrieval_features = np.zeros(
            (len(queries), RETRIEVAL_FEATURE_DIM), dtype=np.float32
        )

    if start_idx < len(queries):
        remaining = queries[start_idx:]
        from tqdm import tqdm
        for i, query in enumerate(
            tqdm(remaining, desc="Retrieval features")
        ):
            abs_idx = start_idx + i
            retrieval_features[abs_idx] = extractor.extract_features(query)

            # Periodic checkpoint
            if (abs_idx + 1) % args.batch_save == 0:
                np.save(checkpoint_path, retrieval_features[: abs_idx + 1])

    # --- Step 5: Save results ---
    # Save retrieval-only features (for ablation)
    ret_path = aug_exp / "retrieval_features_only.npy"
    np.save(ret_path, retrieval_features)
    print(f"\nRetrieval features saved: {ret_path} "
          f"shape={retrieval_features.shape}")

    # Concatenate to make augmented features
    augmented = augment_features(base_features, retrieval_features)
    aug_path = aug_exp / "router_augmented_features.npy"
    np.save(aug_path, augmented)
    print(f"Augmented features saved: {aug_path} shape={augmented.shape}")

    # Copy labels and IDs (unchanged)
    shutil.copy2(
        base_exp / "router_training_labels.npy",
        aug_exp / "router_training_labels.npy",
    )
    shutil.copy2(
        base_exp / "router_training_ids.json",
        aug_exp / "router_training_ids.json",
    )

    # Save as router_training_features.npy for compatibility with
    # existing training scripts that expect this filename
    shutil.copy2(aug_path, aug_exp / "router_training_features.npy")

    # Clean up checkpoint
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    # Print feature statistics
    print(f"\nRetrieval feature statistics:")
    names = RetrievalFeatureExtractor.get_retrieval_feature_names()
    for j, name in enumerate(names):
        col = retrieval_features[:, j]
        print(f"  {name:>25s}: mean={col.mean():.4f} std={col.std():.4f} "
              f"min={col.min():.4f} max={col.max():.4f}")

    print(f"\nDone! Augmented experiment directory: {aug_exp}")


if __name__ == "__main__":
    main()
