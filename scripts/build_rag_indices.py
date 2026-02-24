#!/usr/bin/env python
"""
Build and cache RAG indices (ChromaDB + GraphRAG KG) for retrieval feature extraction.

Usage:
    python -m scripts.build_rag_indices --num-samples 5000
    python -m scripts.build_rag_indices --num-samples 10000
    python -m scripts.build_rag_indices --num-samples 15000
"""
import argparse
import sys
import os
import random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import EMBEDDINGS_DIR
from src.data_loader import load_hotpotqa, get_corpus_from_samples
from src.vector_rag import VectorRAG
from src.graph_rag import GraphRAG
from src.retrieval_features import save_graph_cache, load_graph_cache


def build_indices(num_samples: int, split: str = "train", rebuild: bool = False):
    """Build vector + graph indices for a given sample size."""
    collection_name = f"hotpotqa_{num_samples}"
    graph_cache_path = str(EMBEDDINGS_DIR / f"graph_cache_{collection_name}.pkl")

    # Load samples (same split and shuffle as label generation)
    print(f"Loading {num_samples} HotpotQA samples (split={split})...")
    samples = load_hotpotqa(split=split, num_samples=num_samples)

    # Same deterministic shuffle used in generate_labels.py
    random.seed(42)
    random.shuffle(samples)

    # Extract corpus
    corpus = get_corpus_from_samples(samples)
    print(f"Corpus: {len(corpus)} unique documents")

    # --- Vector index (ChromaDB, persistent) ---
    print(f"\n--- Vector RAG Index ---")
    vector_rag = VectorRAG(
        collection_name=collection_name,
        rebuild_index=rebuild,
    )
    if vector_rag.collection.count() == 0 or rebuild:
        print("Building vector index...")
        vector_rag.index_documents(corpus)
    else:
        print(f"Vector index already exists: {vector_rag.collection.count()} chunks")
    print(f"Vector stats: {vector_rag.get_collection_stats()}")

    # --- Graph index (NetworkX, cached to pickle) ---
    print(f"\n--- Graph RAG Index ---")
    graph_rag = GraphRAG(use_spacy=True)
    if not rebuild and load_graph_cache(graph_rag, graph_cache_path):
        print("Loaded graph from cache")
    else:
        print("Building graph index...")
        graph_rag.index_documents(corpus)
        save_graph_cache(graph_rag, graph_cache_path)
    print(f"Graph stats: {graph_rag.get_graph_stats()}")

    return vector_rag, graph_rag, samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build RAG indices")
    parser.add_argument("--num-samples", type=int, required=True,
                        help="Number of HotpotQA samples (must match label generation)")
    parser.add_argument("--split", type=str, default="train",
                        help="Dataset split (default: train)")
    parser.add_argument("--rebuild", action="store_true",
                        help="Force rebuild even if indices exist")
    args = parser.parse_args()

    build_indices(args.num_samples, args.split, args.rebuild)
