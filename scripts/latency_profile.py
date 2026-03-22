#!/usr/bin/env python
"""
Latency profiler for Vector RAG, Graph RAG, and Hybrid RAG pipelines.

Profiles retrieval and generation latency separately, computes percentile
statistics (p50, p95, p99), and estimates per-query cost.

Usage:
    python -m scripts.latency_profile --dry-run                  # Synthetic timing
    python -m scripts.latency_profile --dry-run --num-queries 50 # Fewer queries
    python -m scripts.latency_profile                            # Live (needs API keys)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Project root on sys.path so `from src.…` works when invoked as a script.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import EXPERIMENTS_DIR, PROCESSED_DATA_DIR


# ---------------------------------------------------------------------------
# Cost constants (USD estimates)
# ---------------------------------------------------------------------------
# OpenAI text-embedding-ada-002: $0.0001 / 1K tokens (~250 tokens per query)
EMBEDDING_COST_PER_QUERY = 0.0001 * (250 / 1000)
# GPT-4.1-nano generation: $0.0001 / 1K input tokens + $0.0004 / 1K output tokens
# Estimate ~800 input tokens (prompt + context) and ~30 output tokens per call.
GENERATION_INPUT_COST = 0.0001 * (800 / 1000)
GENERATION_OUTPUT_COST = 0.0004 * (30 / 1000)
GENERATION_COST_PER_CALL = GENERATION_INPUT_COST + GENERATION_OUTPUT_COST

# SpaCy NER + NetworkX traversal: negligible dollar cost, but compute cost
# estimated as equivalent to a fraction of an API call based on CPU time.
GRAPH_COMPUTE_COST_PER_QUERY = 0.00001  # symbolic


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_queries(data_path: Path, num_queries: int) -> list:
    """Load a sample of queries from the HotPotQA dataset."""
    with open(data_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    # Deterministic sample
    rng = np.random.RandomState(42)
    indices = rng.choice(len(samples), size=min(num_queries, len(samples)), replace=False)
    selected = [samples[i] for i in sorted(indices)]
    return selected


def percentiles(values: list) -> dict:
    """Compute p50, p95, p99, mean, std for a list of values."""
    arr = np.array(values)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


# ---------------------------------------------------------------------------
# Dry-run synthetic timing
# ---------------------------------------------------------------------------
def dry_run_profile(num_queries: int) -> dict:
    """
    Generate synthetic latency data based on empirical characteristics.

    Distributions (all in milliseconds):
        Vector retrieval:  N(50, 15)
        Graph retrieval:   N(500, 100)
        Hybrid retrieval:  Vector + Graph (independent)
        Generation:        N(200, 50)   — same model for all three
    """
    rng = np.random.RandomState(42)

    methods = {}
    for name, retrieval_mu, retrieval_sigma in [
        ("vector_rag", 50, 15),
        ("graph_rag", 500, 100),
    ]:
        retrieval_times = np.abs(rng.normal(retrieval_mu, retrieval_sigma, num_queries))
        generation_times = np.abs(rng.normal(200, 50, num_queries))
        total_times = retrieval_times + generation_times

        methods[name] = {
            "retrieval_ms": retrieval_times.tolist(),
            "generation_ms": generation_times.tolist(),
            "total_ms": total_times.tolist(),
        }

    # Hybrid = vector retrieval + graph retrieval (parallel would be max; here
    # they run sequentially as in the actual HybridRAG.retrieve implementation).
    hybrid_retrieval = (
        np.array(methods["vector_rag"]["retrieval_ms"])
        + np.array(methods["graph_rag"]["retrieval_ms"])
    )
    hybrid_generation = np.abs(rng.normal(200, 50, num_queries))
    methods["hybrid_rag"] = {
        "retrieval_ms": hybrid_retrieval.tolist(),
        "generation_ms": hybrid_generation.tolist(),
        "total_ms": (hybrid_retrieval + hybrid_generation).tolist(),
    }

    return methods


# ---------------------------------------------------------------------------
# Live profiling
# ---------------------------------------------------------------------------
def live_profile(queries: list) -> dict:
    """
    Time actual RAG pipeline calls for each query.

    Requires:
        - OPENAI_API_KEY set in environment
        - ChromaDB index built (run scripts/build_rag_indices.py first)
        - SpaCy model downloaded
    """
    from src.vector_rag import VectorRAG
    from src.graph_rag import GraphRAG
    from src.hybrid_rag import HybridRAG

    print("Initializing RAG pipelines...")
    vector_rag = VectorRAG()
    graph_rag = GraphRAG()
    hybrid_rag = HybridRAG(vector_rag=vector_rag, graph_rag=graph_rag)

    methods = {
        "vector_rag": {"retrieval_ms": [], "generation_ms": [], "total_ms": []},
        "graph_rag": {"retrieval_ms": [], "generation_ms": [], "total_ms": []},
        "hybrid_rag": {"retrieval_ms": [], "generation_ms": [], "total_ms": []},
    }

    pipelines = [
        ("vector_rag", vector_rag),
        ("graph_rag", graph_rag),
        ("hybrid_rag", hybrid_rag),
    ]

    total = len(queries)
    for idx, sample in enumerate(queries, 1):
        question = sample["question"]
        if idx % 10 == 0 or idx == 1:
            print(f"  Query {idx}/{total}: {question[:60]}...")

        for method_name, pipeline in pipelines:
            result = pipeline.query(question)
            timing = result["timing"]
            methods[method_name]["retrieval_ms"].append(timing["retrieval_ms"])
            methods[method_name]["generation_ms"].append(timing["generation_ms"])
            methods[method_name]["total_ms"].append(timing["total_ms"])

    return methods


# ---------------------------------------------------------------------------
# Cost estimation
# ---------------------------------------------------------------------------
def estimate_costs(methods: dict) -> dict:
    """Estimate per-query USD cost for each method."""
    costs = {}
    for name, timings in methods.items():
        n = len(timings["total_ms"])
        if name == "vector_rag":
            # 1 embedding call + 1 generation call
            per_query = EMBEDDING_COST_PER_QUERY + GENERATION_COST_PER_CALL
        elif name == "graph_rag":
            # SpaCy NER (local) + graph traversal (local) + 1 generation call
            per_query = GRAPH_COMPUTE_COST_PER_QUERY + GENERATION_COST_PER_CALL
        elif name == "hybrid_rag":
            # 1 embedding call + SpaCy/graph + 1 generation call
            per_query = (
                EMBEDDING_COST_PER_QUERY
                + GRAPH_COMPUTE_COST_PER_QUERY
                + GENERATION_COST_PER_CALL
            )
        else:
            per_query = 0.0

        costs[name] = {
            "per_query_usd": round(per_query, 8),
            "total_usd": round(per_query * n, 6),
            "num_queries": n,
        }
    return costs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Profile latency for Vector, Graph, and Hybrid RAG pipelines."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate synthetic timing data instead of calling live APIs.",
    )
    parser.add_argument(
        "--num-queries",
        type=int,
        default=100,
        help="Number of queries to profile (default: 100).",
    )
    args = parser.parse_args()

    # Paths
    data_path = PROCESSED_DATA_DIR / "hotpotqa_5000.json"
    output_dir = EXPERIMENTS_DIR / "5k_v2"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "latency_profile.json"

    mode = "dry-run (synthetic)" if args.dry_run else "live"
    print(f"Latency profiler  |  mode={mode}  |  num_queries={args.num_queries}")
    print(f"Output: {output_path}")
    print()

    # Load queries (needed for live mode; also used to log count)
    if data_path.exists():
        queries = load_queries(data_path, args.num_queries)
        num_queries = len(queries)
        print(f"Loaded {num_queries} queries from {data_path.name}")
    else:
        if not args.dry_run:
            print(f"ERROR: Data file not found at {data_path}")
            print("Use --dry-run to generate synthetic data without the dataset.")
            sys.exit(1)
        queries = []
        num_queries = args.num_queries
        print(f"Data file not found; using {num_queries} synthetic queries (dry-run).")

    # Profile
    print()
    if args.dry_run:
        print("Generating synthetic latency data...")
        methods = dry_run_profile(num_queries)
    else:
        print("Running live latency profiling...")
        methods = live_profile(queries)

    # Compute statistics
    print("\nComputing statistics...")
    statistics = {}
    for name, timings in methods.items():
        statistics[name] = {
            "retrieval": percentiles(timings["retrieval_ms"]),
            "generation": percentiles(timings["generation_ms"]),
            "total": percentiles(timings["total_ms"]),
        }

    # Cost estimation
    costs = estimate_costs(methods)

    # Assemble output
    output = {
        "mode": "dry_run" if args.dry_run else "live",
        "num_queries": num_queries,
        "statistics": statistics,
        "costs": costs,
        "raw_timings": {
            name: {
                "retrieval_ms": timings["retrieval_ms"],
                "generation_ms": timings["generation_ms"],
                "total_ms": timings["total_ms"],
            }
            for name, timings in methods.items()
        },
    }

    # Save
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {output_path}")

    # Print summary table
    print(f"\n{'='*78}")
    print(f"  LATENCY PROFILE SUMMARY  ({mode}, n={num_queries})")
    print(f"{'='*78}")
    header = (
        f"{'Method':<14} {'Retrieval p50':>14} {'Retrieval p95':>14} "
        f"{'Gen p50':>10} {'Total p50':>11} {'Cost/q':>10}"
    )
    print(header)
    print("-" * len(header))
    for name in ["vector_rag", "graph_rag", "hybrid_rag"]:
        s = statistics[name]
        c = costs[name]
        print(
            f"{name:<14} {s['retrieval']['p50']:>11.1f} ms {s['retrieval']['p95']:>11.1f} ms "
            f"{s['generation']['p50']:>7.1f} ms {s['total']['p50']:>8.1f} ms "
            f"${c['per_query_usd']:.6f}"
        )

    print(f"\n{'='*78}")
    print(f"  LATENCY PERCENTILES (ms)")
    print(f"{'='*78}")
    for name in ["vector_rag", "graph_rag", "hybrid_rag"]:
        s = statistics[name]
        print(f"\n  {name}:")
        for stage in ["retrieval", "generation", "total"]:
            st = s[stage]
            print(
                f"    {stage:<12}  "
                f"p50={st['p50']:7.1f}  p95={st['p95']:7.1f}  p99={st['p99']:7.1f}  "
                f"mean={st['mean']:7.1f}  std={st['std']:6.1f}"
            )

    print("\nDone.")


if __name__ == "__main__":
    main()
