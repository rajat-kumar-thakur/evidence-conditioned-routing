"""
End-to-end evaluation pipeline for AdaptiveRAG.

Evaluates the full pipeline: Router → RAG method → LLM answer → F1/EM.
Compares against all baselines: Always-Vector, Always-Graph, Always-Hybrid,
Random, Oracle, Heuristic, and Majority-Class.
"""
import json
import argparse
import time
from datetime import datetime
from typing import Dict, Any, List, Optional
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .config import (
    PROCESSED_DATA_DIR, EXPERIMENTS_DIR,
    OPENAI_API_KEY, VECTOR_TOP_K
)
from .data_loader import load_samples, get_corpus_from_samples
from .vector_rag import VectorRAG
from .graph_rag import GraphRAG
from .hybrid_rag import HybridRAG
from .router import AdaptiveRouter
from .router_regression import RegressionRouter
from .baselines import (
    get_all_baselines, OracleBaseline, evaluate_oracle,
    METHOD_VECTOR, METHOD_GRAPH, METHOD_HYBRID
)
from .utils import compute_f1, compute_exact_match


def _answer_in_docs(answer: str, docs: List[str]) -> bool:
    if not answer:
        return False
    ans = answer.lower()
    return any(ans in doc.lower() for doc in docs)


def evaluate_method(
    samples: List[Dict[str, Any]],
    method_name: str,
    route_fn,
    vector_rag: VectorRAG,
    graph_rag: GraphRAG,
    hybrid_rag: HybridRAG,
    skip_llm: bool = False,
    vector_top_k: int = VECTOR_TOP_K,
    graph_max_docs: int = 10,
) -> Dict[str, Any]:
    """
    Evaluate a single routing method on all samples.

    Args:
        samples: Test samples with 'question' and 'answer' keys.
        method_name: Name for this method (for reporting).
        route_fn: Callable that takes a query string and returns METHOD_VECTOR/GRAPH/HYBRID.
        vector_rag, graph_rag, hybrid_rag: RAG instances.
        skip_llm: If True, use retrieval-only heuristic for F1.

    Returns:
        Dict with avg_f1, avg_em, avg_latency, per-sample results, etc.
    """
    f1s, ems = [], []
    retrieval_times, generation_times, total_times = [], [], []
    hit_rates = []
    routing_decisions = []
    per_sample_results = []

    for sample in tqdm(samples, desc=f"Evaluating {method_name}"):
        question = sample["question"]
        answer = sample["answer"]

        # Get routing decision
        decision = route_fn(question)
        routing_decisions.append(decision)
        selected = decision.lower()

        sample_start = time.time()

        if skip_llm:
            if selected == "vector":
                docs, ret_ms = vector_rag.retrieve(question, top_k=vector_top_k)
            elif selected == "graph":
                docs, ret_ms = graph_rag.retrieve(
                    question, max_docs=graph_max_docs,
                    allow_llm_extraction=False, allow_fallback=True
                )
            elif selected == "hybrid":
                docs, ret_ms = hybrid_rag.retrieve(
                    question, vector_top_k=vector_top_k,
                    graph_max_docs=graph_max_docs,
                    allow_llm_extraction=False, allow_fallback=True
                )
            else:
                raise ValueError(f"Unknown method: {selected}")

            hit = _answer_in_docs(answer, docs)
            f1 = 1.0 if hit else 0.0
            em = 1.0 if hit else 0.0
            gen_ms = 0.0
            total_ms = ret_ms
            pred_answer = "[retrieval-only]"
        else:
            if selected == "vector":
                result = vector_rag.query(question, top_k=vector_top_k)
            elif selected == "graph":
                result = graph_rag.query(question, max_docs=graph_max_docs)
            elif selected == "hybrid":
                result = hybrid_rag.query(
                    question, vector_top_k=vector_top_k, graph_max_docs=graph_max_docs
                )
            else:
                raise ValueError(f"Unknown method: {selected}")

            pred_answer = result["answer"]
            f1 = compute_f1(pred_answer, answer)
            em = compute_exact_match(pred_answer, answer)
            ret_ms = result["timing"]["retrieval_ms"]
            gen_ms = result["timing"]["generation_ms"]
            total_ms = result["timing"]["total_ms"]
            hit = _answer_in_docs(answer, result["retrieved_docs"])

        f1s.append(f1)
        ems.append(em)
        retrieval_times.append(ret_ms)
        generation_times.append(gen_ms)
        total_times.append(total_ms)
        hit_rates.append(1.0 if hit else 0.0)

        per_sample_results.append({
            "id": sample.get("id", ""),
            "question": question,
            "decision": decision,
            "f1": f1,
            "em": em,
            "retrieval_ms": ret_ms,
            "total_ms": total_ms,
        })

    n = len(samples)
    decision_counts = {
        METHOD_VECTOR: routing_decisions.count(METHOD_VECTOR),
        METHOD_GRAPH: routing_decisions.count(METHOD_GRAPH),
        METHOD_HYBRID: routing_decisions.count(METHOD_HYBRID),
    }

    return {
        "method": method_name,
        "samples": n,
        "avg_f1": sum(f1s) / n if n else 0,
        "avg_em": sum(ems) / n if n else 0,
        "avg_retrieval_ms": sum(retrieval_times) / n if n else 0,
        "avg_generation_ms": sum(generation_times) / n if n else 0,
        "avg_total_ms": sum(total_times) / n if n else 0,
        "answer_hit_rate": sum(hit_rates) / n if n else 0,
        "routing_distribution": decision_counts,
        "routing_pcts": {k: v / n * 100 for k, v in decision_counts.items()} if n else {},
        "skip_llm": skip_llm,
        "per_sample": per_sample_results,
    }


def run_full_evaluation(
    test_data_file: str,
    router_model_path: str = None,
    regression_model_path: str = None,
    collection_name: str = None,
    skip_llm: bool = False,
    limit: int = None,
    save_dir: str = None,
    oracle_labels_file: str = None,
) -> Dict[str, Any]:
    """
    Run full end-to-end evaluation comparing AdaptiveRAG against all baselines.

    Args:
        test_data_file: JSON file with test samples.
        router_model_path: Path to trained classification router (.pt).
        regression_model_path: Path to trained regression router (.pt).
        collection_name: ChromaDB collection name.
        skip_llm: Skip LLM generation (retrieval-only).
        limit: Max samples to evaluate.
        save_dir: Directory to save results.
        oracle_labels_file: JSON with pre-computed F1 scores for oracle baseline.
    """
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set.")

    # Load test samples
    samples = load_samples(test_data_file)
    if limit:
        samples = samples[:limit]
    print(f"Loaded {len(samples)} test samples from {test_data_file}")

    # Build indices
    corpus = get_corpus_from_samples(samples)
    coll_name = collection_name or f"eval_{Path(test_data_file).stem}"

    print("\nBuilding indices...")
    vector_rag = VectorRAG(collection_name=coll_name)
    if vector_rag.collection.count() == 0:
        vector_rag.index_documents(corpus)

    graph_rag = GraphRAG()
    graph_rag.index_documents(corpus)

    hybrid_rag = HybridRAG(vector_rag, graph_rag)

    # Prepare methods to evaluate
    methods = {}

    # 1. Static baselines
    for baseline in get_all_baselines():
        methods[baseline.name] = baseline.route

    # 2. Classification router (if provided)
    if router_model_path and Path(router_model_path).exists():
        clf_router = AdaptiveRouter(router_model_path)
        methods["AdaptiveRAG (Classification)"] = lambda q, r=clf_router: r.route(q)[0]

    # 3. Regression router (if provided)
    if regression_model_path and Path(regression_model_path).exists():
        reg_router = RegressionRouter(regression_model_path)
        methods["AdaptiveRAG (Regression)"] = lambda q, r=reg_router: r.route(q)[0]

    # Run evaluation for each method
    all_results = {}
    for name, route_fn in methods.items():
        print(f"\n{'='*60}")
        print(f"  Evaluating: {name}")
        print(f"{'='*60}")

        result = evaluate_method(
            samples=samples,
            method_name=name,
            route_fn=route_fn,
            vector_rag=vector_rag,
            graph_rag=graph_rag,
            hybrid_rag=hybrid_rag,
            skip_llm=skip_llm,
        )
        # Drop per-sample details for the summary (keep for detailed output)
        per_sample = result.pop("per_sample")
        all_results[name] = result

        print(f"  F1={result['avg_f1']:.4f}  EM={result['avg_em']:.4f}  "
              f"Latency={result['avg_total_ms']:.0f}ms  "
              f"Routing: {result['routing_distribution']}")

        # Save per-sample details if save_dir is set
        if save_dir:
            out = Path(save_dir)
            out.mkdir(parents=True, exist_ok=True)
            safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")
            detail_path = out / f"details_{safe_name}.json"
            with open(detail_path, 'w') as f:
                json.dump(per_sample, f, indent=2)

    # Oracle baseline (from pre-computed labels if available)
    if oracle_labels_file:
        oracle_path = PROCESSED_DATA_DIR / oracle_labels_file
        if oracle_path.exists():
            with open(oracle_path, 'r') as f:
                oracle_samples = json.load(f)
            oracle_result = evaluate_oracle(oracle_samples)
            all_results["Oracle"] = {
                "method": "Oracle",
                "avg_f1": oracle_result["oracle_avg_f1"],
                "selection_counts": oracle_result["selection_counts"],
                "selection_pcts": oracle_result["selection_pcts"],
                "note": "Upper bound using pre-computed per-method F1 scores",
            }
            print(f"\nOracle F1 (upper bound): {oracle_result['oracle_avg_f1']:.4f}")
            print(f"  Distribution: {oracle_result['selection_pcts']}")

    # Print comparison table
    print(f"\n{'='*80}")
    print(f"  END-TO-END COMPARISON")
    print(f"{'='*80}")
    header = f"{'Method':<35} {'F1':>7} {'EM':>7} {'Latency':>10} {'Hit Rate':>10}"
    print(header)
    print("-" * len(header))
    for name, r in sorted(all_results.items(), key=lambda x: x[1].get("avg_f1", 0), reverse=True):
        f1 = r.get("avg_f1", 0)
        em = r.get("avg_em", 0)
        lat = r.get("avg_total_ms", 0)
        hr = r.get("answer_hit_rate", 0)
        print(f"{name:<35} {f1:>7.4f} {em:>7.4f} {lat:>9.0f}ms {hr:>9.2%}")

    # Save summary
    if save_dir:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        summary = {
            "evaluated_at": datetime.now().isoformat(),
            "test_data": test_data_file,
            "num_samples": len(samples),
            "skip_llm": skip_llm,
            "results": all_results,
        }
        summary_path = out / "end_to_end_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"\nSummary saved to: {summary_path}")

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="End-to-end AdaptiveRAG evaluation")
    parser.add_argument("--test-data", type=str, required=True,
                        help="Test data JSON file in data/processed/")
    parser.add_argument("--router-model", type=str, default=None,
                        help="Path to classification router model (.pt)")
    parser.add_argument("--regression-model", type=str, default=None,
                        help="Path to regression router model (.pt)")
    parser.add_argument("--oracle-labels", type=str, default=None,
                        help="JSON file with pre-computed F1 scores for oracle")
    parser.add_argument("--collection-name", type=str, default=None)
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--save-dir", type=str, default=None,
                        help="Directory under experiments/ to save results")

    args = parser.parse_args()

    save_dir = None
    if args.save_dir:
        save_dir = str(EXPERIMENTS_DIR / args.save_dir / "end_to_end")

    run_full_evaluation(
        test_data_file=args.test_data,
        router_model_path=args.router_model,
        regression_model_path=args.regression_model,
        collection_name=args.collection_name,
        skip_llm=args.skip_llm,
        limit=args.limit,
        save_dir=save_dir,
        oracle_labels_file=args.oracle_labels,
    )
