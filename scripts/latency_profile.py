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
def live_profile(
    queries: list,
    collection: str,
    graph_cache: str,
    llm_model: str,
    warmup: int = 3,
    time_routers: bool = True,
) -> tuple:
    """
    Time the real pipelines, one query at a time (no concurrency).

    Per query: Vector, Graph and Hybrid RAG (retrieval and generation timed separately),
    and optionally the routers: MLP feature extraction + inference, and the decision
    models with the query alone and with the vector passages. The first ``warmup``
    queries are run but not recorded (connection setup, lazy model loading).

    Requires OPENAI_API_KEY (and GEMINI_API_KEY for the Gemini router), the Chroma
    collection, the pickled graph cache, and spaCy ``en_core_web_lg``.
    """
    from src.vector_rag import VectorRAG
    from src.graph_rag import GraphRAG
    from src.hybrid_rag import HybridRAG
    from src.retrieval_features import load_graph_cache

    print(f"Initializing RAG pipelines (collection={collection}, generator={llm_model})...")
    vector_rag = VectorRAG(collection_name=collection, llm_model=llm_model)
    if vector_rag.collection.count() == 0:
        raise RuntimeError(f"Chroma collection '{collection}' is empty")
    graph_rag = GraphRAG(llm_model=llm_model)
    if not load_graph_cache(graph_rag, graph_cache):
        raise RuntimeError(f"graph cache not found: {graph_cache}")
    hybrid_rag = HybridRAG(vector_rag=vector_rag, graph_rag=graph_rag)

    methods = {name: {"retrieval_ms": [], "generation_ms": [], "total_ms": []}
               for name in ("vector_rag", "graph_rag", "hybrid_rag")}
    pipelines = [("vector_rag", vector_rag), ("graph_rag", graph_rag), ("hybrid_rag", hybrid_rag)]

    routers = {}
    if time_routers:
        import torch
        from src.features import FeatureExtractor
        from src.router import AdaptiveRouter
        from src.decision_clients import make_client
        from src.decision_prompts import build_evidence_input, build_query_input, question_set

        extractor = FeatureExtractor()
        mlp = AdaptiveRouter()
        mlp.load(str(EXPERIMENTS_DIR / "5k_v2" / "router_binary_smote_focal.pt"))
        decision_clients = {p: make_client(p) for p in ("openai", "gemini")}
        routers = {"mlp_features_ms": [], "mlp_inference_ms": []}
        for p in decision_clients:
            routers[f"{p}_query_ms"] = []
            routers[f"{p}_evidence_ms"] = []

    total = len(queries)
    for idx, sample in enumerate(queries, 1):
        question = sample["question"]
        record = idx > warmup
        if idx % 10 == 0 or idx == 1:
            print(f"  Query {idx}/{total}{'' if record else ' (warm-up)'}: {question[:60]}...", flush=True)

        vector_context = None
        for method_name, pipeline in pipelines:
            result = pipeline.query(question)
            timing = result["timing"]
            if method_name == "vector_rag":
                vector_context = result["context"]
            if record:
                methods[method_name]["retrieval_ms"].append(timing["retrieval_ms"])
                methods[method_name]["generation_ms"].append(timing["generation_ms"])
                methods[method_name]["total_ms"].append(timing["total_ms"])

        if time_routers:
            t0 = time.perf_counter()
            feats = extractor.extract_features(question)
            t1 = time.perf_counter()
            with torch.no_grad():
                mlp.model.predict_proba(torch.FloatTensor(feats[None, :]).to(next(mlp.model.parameters()).device))
            t2 = time.perf_counter()
            timings = {"mlp_features_ms": (t1 - t0) * 1000, "mlp_inference_ms": (t2 - t1) * 1000}
            for p, client in decision_clients.items():
                res_q = client.ask(build_query_input(question), question_set("query"))
                res_e = client.ask(build_evidence_input(question, vector_context or ""), question_set("evidence"))
                timings[f"{p}_query_ms"] = res_q.latency_ms if res_q.error is None else None
                timings[f"{p}_evidence_ms"] = res_e.latency_ms if res_e.error is None else None
            if record:
                for k, v in timings.items():
                    if v is not None:
                        routers[k].append(v)

    return methods, routers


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
    parser.add_argument("--collection", default="hotpotqa_5000", help="Chroma collection (live mode)")
    parser.add_argument("--graph-cache", default=None, help="pickled graph cache (live mode)")
    parser.add_argument("--llm-model", default="gpt-6-luna",
                        help="generator for live mode (gpt-4.1-nano used for the labels is retired)")
    parser.add_argument("--warmup", type=int, default=3, help="unrecorded warm-up queries (live mode)")
    parser.add_argument("--no-routers", action="store_true", help="skip router timing (live mode)")
    args = parser.parse_args()

    # Paths
    data_path = PROCESSED_DATA_DIR / "hotpotqa_5000.json"
    output_dir = EXPERIMENTS_DIR / "5k_v2"
    output_dir.mkdir(parents=True, exist_ok=True)
    # Live results never overwrite the synthetic file, which is kept as an audit record.
    output_path = output_dir / ("latency_profile.json" if args.dry_run else "latency_profile_live.json")

    mode = "dry-run (synthetic)" if args.dry_run else "live"
    print(f"Latency profiler  |  mode={mode}  |  num_queries={args.num_queries}")
    print(f"Output: {output_path}")
    print()

    # Load queries (needed for live mode; also used to log count)
    if not args.dry_run:
        # Live: validation queries of the router split (plus warm-up queries taken first)
        from src.decision_data import HOTPOT5K, load_items, load_split
        split = load_split()
        items = load_items(HOTPOT5K)
        queries = [items[i] for i in split.val_idx[: args.num_queries + args.warmup]]
        num_queries = len(queries) - args.warmup
        print(f"Loaded {len(queries)} validation queries ({args.warmup} warm-up)")
    elif data_path.exists():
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
    routers = {}
    if args.dry_run:
        print("Generating synthetic latency data...")
        methods = dry_run_profile(num_queries)
    else:
        print("Running live latency profiling...")
        from src.config import EMBEDDINGS_DIR
        graph_cache = args.graph_cache or str(EMBEDDINGS_DIR / f"graph_cache_{args.collection}.pkl")
        methods, routers = live_profile(queries, args.collection, graph_cache, args.llm_model,
                                        warmup=args.warmup, time_routers=not args.no_routers)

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
        # The symbolic cost constants assume gpt-4.1-nano; they are only kept for dry runs.
        "costs": costs if args.dry_run else None,
        "raw_timings": {
            name: {
                "retrieval_ms": timings["retrieval_ms"],
                "generation_ms": timings["generation_ms"],
                "total_ms": timings["total_ms"],
            }
            for name, timings in methods.items()
        },
    }
    if not args.dry_run:
        import datetime
        import platform
        output["environment"] = {
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "generator_model": args.llm_model,
            "collection": args.collection,
            "sequential": True,
            "warmup_excluded": args.warmup,
            "note": "Client-side wall-clock times; API calls include network round trips from the client machine.",
        }
        output["routers"] = {k: percentiles(v) for k, v in routers.items() if v}
        output["raw_router_timings"] = routers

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
