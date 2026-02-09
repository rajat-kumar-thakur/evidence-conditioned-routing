"""
Evaluation script for VectorRAG, GraphRAG, HybridRAG, and Adaptive routing.
"""
import argparse
import json
from datetime import datetime
from typing import Dict, Any, List

from .config import (
    PROCESSED_DATA_DIR, VECTOR_TOP_K, EXPERIMENTS_DIR,
    OPENAI_API_KEY
)
from .data_loader import load_samples, get_corpus_from_samples
from .utils import compute_f1, compute_exact_match
from .vector_rag import VectorRAG
from .graph_rag import GraphRAG
from .hybrid_rag import HybridRAG
from .router import AdaptiveRouter


def _answer_in_docs(answer: str, docs: List[str]) -> bool:
    if not answer:
        return False
    ans = answer.lower()
    return any(ans in doc.lower() for doc in docs)


def evaluate_samples(
    samples: List[Dict[str, Any]],
    method: str,
    vector_rag: VectorRAG,
    graph_rag: GraphRAG,
    hybrid_rag: HybridRAG,
    router: AdaptiveRouter = None,
    vector_top_k: int = VECTOR_TOP_K,
    graph_max_docs: int = 10,
    hybrid_max_docs: int = 12,
    skip_llm: bool = False
) -> Dict[str, Any]:
    f1s = []
    ems = []
    retrieval_times = []
    generation_times = []
    total_times = []
    hit_rate = []

    for sample in samples:
        question = sample["question"]
        answer = sample["answer"]

        if method == "adaptive":
            if router is None:
                raise ValueError("Adaptive method requires a router model.")
            decision, _ = router.route(question)
            selected = decision.lower()
        else:
            selected = method

        if skip_llm:
            if selected == "vector":
                docs, retrieval_ms = vector_rag.retrieve(question, top_k=vector_top_k)
            elif selected == "graph":
                docs, retrieval_ms = graph_rag.retrieve(
                    question,
                    max_docs=graph_max_docs,
                    allow_llm_extraction=False,
                    allow_fallback=True
                )
            elif selected == "hybrid":
                docs, retrieval_ms = hybrid_rag.retrieve(
                    question,
                    vector_top_k=vector_top_k,
                    graph_max_docs=graph_max_docs,
                    allow_llm_extraction=False,
                    allow_fallback=True
                )
            else:
                raise ValueError(f"Unknown method: {selected}")

            hit = _answer_in_docs(answer, docs)
            f1 = 1.0 if hit else 0.0
            em = 1.0 if hit else 0.0
            gen_ms = 0.0
            total_ms = retrieval_ms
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

            pred = result["answer"]
            f1 = compute_f1(pred, answer)
            em = compute_exact_match(pred, answer)
            retrieval_ms = result["timing"]["retrieval_ms"]
            gen_ms = result["timing"]["generation_ms"]
            total_ms = result["timing"]["total_ms"]
            hit = _answer_in_docs(answer, result["retrieved_docs"])

        f1s.append(f1)
        ems.append(em)
        retrieval_times.append(retrieval_ms)
        generation_times.append(gen_ms)
        total_times.append(total_ms)
        hit_rate.append(1.0 if hit else 0.0)

    summary = {
        "method": method,
        "samples": len(samples),
        "avg_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "avg_em": sum(ems) / len(ems) if ems else 0.0,
        "avg_retrieval_ms": sum(retrieval_times) / len(retrieval_times) if retrieval_times else 0.0,
        "avg_generation_ms": sum(generation_times) / len(generation_times) if generation_times else 0.0,
        "avg_total_ms": sum(total_times) / len(total_times) if total_times else 0.0,
        "answer_hit_rate": sum(hit_rate) / len(hit_rate) if hit_rate else 0.0,
        "skip_llm": skip_llm
    }

    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG methods")
    parser.add_argument("--data", type=str, default="hotpotqa_100.json", help="Dataset file in processed/")
    parser.add_argument("--method", type=str, default="vector",
                        choices=["vector", "graph", "hybrid", "adaptive"],
                        help="Evaluation method")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples")
    parser.add_argument("--skip-llm", action="store_true", help="Skip LLM generation")
    parser.add_argument("--vector-top-k", type=int, default=VECTOR_TOP_K, help="Vector top-k")
    parser.add_argument("--graph-max-docs", type=int, default=10, help="Graph max docs")
    parser.add_argument("--hybrid-max-docs", type=int, default=12, help="Hybrid max docs")
    parser.add_argument("--collection-name", type=str, default=None, help="Chroma collection name")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild vector index")
    parser.add_argument("--router-model", type=str, default=None, help="Router model path (adaptive only)")
    parser.add_argument("--save", action="store_true", help="Save summary JSON to experiments/results")

    args = parser.parse_args()

    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set. Set it in .env.")

    # Load data
    samples = load_samples(args.data)
    if args.limit:
        samples = samples[:args.limit]

    # Build indices
    corpus = get_corpus_from_samples(samples)
    collection_name = args.collection_name or f"eval_{args.data.replace('.json', '')}"

    vector_rag = VectorRAG(collection_name=collection_name, rebuild_index=args.rebuild_index)
    if vector_rag.collection.count() == 0:
        vector_rag.index_documents(corpus)

    graph_rag = GraphRAG()
    graph_rag.index_documents(corpus)

    hybrid_rag = HybridRAG(vector_rag, graph_rag, max_docs=args.hybrid_max_docs)

    router = None
    if args.method == "adaptive":
        if not args.router_model:
            raise ValueError("--router-model is required for adaptive method")
        router = AdaptiveRouter(args.router_model)

    summary = evaluate_samples(
        samples=samples,
        method=args.method,
        vector_rag=vector_rag,
        graph_rag=graph_rag,
        hybrid_rag=hybrid_rag,
        router=router,
        vector_top_k=args.vector_top_k,
        graph_max_docs=args.graph_max_docs,
        hybrid_max_docs=args.hybrid_max_docs,
        skip_llm=args.skip_llm
    )

    print("\nEvaluation Summary")
    print("-" * 50)
    for k, v in summary.items():
        print(f"{k}: {v}")

    if args.save:
        out_dir = EXPERIMENTS_DIR / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"eval_{args.method}_{timestamp}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved summary to {out_path}")


if __name__ == "__main__":
    main()
