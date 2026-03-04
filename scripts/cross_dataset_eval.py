#!/usr/bin/env python
"""
Cross-dataset evaluation for journal-quality generalizability analysis.

Evaluates the AdaptiveRAG router (trained on HotpotQA) on:
  1. HotpotQA dev (in-distribution)
  2. 2WikiMultiHopQA dev (out-of-distribution)
  3. MuSiQue dev (out-of-distribution)

For each dataset:
  - Loads N samples
  - Builds per-dataset vector index + knowledge graph
  - Runs evaluation with: AdaptiveRouter, Always-Vector, Always-Graph,
    Always-Hybrid, Heuristic, and reports F1/EM/latency

Usage:
    python -m scripts.cross_dataset_eval --exp-dir 5k_v2 --samples 200
    python -m scripts.cross_dataset_eval --exp-dir 5k_v2 --samples 200 --skip-llm
"""
import argparse
import json
import sys
import os
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import EXPERIMENTS_DIR, PROCESSED_DATA_DIR
from src.data_loader import (
    load_hotpotqa, load_2wikimultihopqa, load_musique,
    get_corpus_from_samples, save_samples,
)
from src.end_to_end_eval import evaluate_method
from src.baselines import (
    AlwaysVectorBaseline, AlwaysGraphBaseline, AlwaysHybridBaseline,
    HeuristicBaseline, METHOD_VECTOR, METHOD_GRAPH, METHOD_HYBRID,
)


DATASET_LOADERS = {
    "hotpotqa": load_hotpotqa,
    "2wikimultihopqa": load_2wikimultihopqa,
    "musique": load_musique,
}


def load_router(exp_dir: str):
    """Load trained AdaptiveRouter from experiment directory."""
    from src.router import AdaptiveRouter

    base = EXPERIMENTS_DIR / exp_dir

    # Find best model
    for candidate in [
        "router_binary_smote_focal.pt",
        "router_binary_smote.pt",
        "router_binary.pt",
        "router_model_smote_focal.pt",
        "router_model.pt",
    ]:
        p = base / candidate
        if p.exists():
            print(f"Loading router: {p}")
            router = AdaptiveRouter(model_path=str(p))
            return router

    print("WARNING: No router model found, skipping AdaptiveRAG evaluation")
    return None


def build_rag_systems(corpus, collection_name: str):
    """Build Vector, Graph, and Hybrid RAG systems for a dataset."""
    from src.vector_rag import VectorRAG
    from src.graph_rag import GraphRAG
    from src.hybrid_rag import HybridRAG

    print(f"\n  Building Vector RAG index ({len(corpus)} docs)...")
    t0 = time.time()
    vector_rag = VectorRAG(collection_name=collection_name)
    vector_rag.index_documents(corpus)
    print(f"  Vector index built in {time.time()-t0:.1f}s")

    print(f"  Building Knowledge Graph...")
    t0 = time.time()
    graph_rag = GraphRAG()
    graph_rag.index_documents(corpus)
    print(f"  KG built in {time.time()-t0:.1f}s "
          f"({graph_rag.graph.number_of_nodes()} nodes, "
          f"{graph_rag.graph.number_of_edges()} edges)")

    hybrid_rag = HybridRAG(vector_rag, graph_rag)

    return vector_rag, graph_rag, hybrid_rag


def evaluate_dataset(
    dataset_name: str,
    samples: list,
    vector_rag,
    graph_rag,
    hybrid_rag,
    router=None,
    skip_llm: bool = False,
) -> dict:
    """Evaluate all methods on a single dataset."""
    print(f"\n{'='*60}")
    print(f"Evaluating: {dataset_name} ({len(samples)} samples)")
    print(f"{'='*60}")

    results = {}

    # Define methods to evaluate
    baselines = [
        ("Always-Vector", AlwaysVectorBaseline()),
        ("Always-Graph", AlwaysGraphBaseline()),
        ("Always-Hybrid", AlwaysHybridBaseline()),
        ("Heuristic", HeuristicBaseline()),
    ]

    for method_name, baseline in baselines:
        print(f"\n  Running {method_name}...")
        route_fn = baseline.route
        result = evaluate_method(
            samples=samples,
            method_name=method_name,
            route_fn=route_fn,
            vector_rag=vector_rag,
            graph_rag=graph_rag,
            hybrid_rag=hybrid_rag,
            skip_llm=skip_llm,
        )
        results[method_name] = result
        print(f"    F1={result['avg_f1']:.4f}, EM={result['avg_em']:.4f}, "
              f"Latency={result['avg_total_ms']:.0f}ms")

    # AdaptiveRAG router
    if router is not None:
        print(f"\n  Running AdaptiveRAG Router...")

        def adaptive_route(query):
            decision, _ = router.route(query)
            return decision

        result = evaluate_method(
            samples=samples,
            method_name="AdaptiveRAG",
            route_fn=adaptive_route,
            vector_rag=vector_rag,
            graph_rag=graph_rag,
            hybrid_rag=hybrid_rag,
            skip_llm=skip_llm,
        )
        results["AdaptiveRAG"] = result
        print(f"    F1={result['avg_f1']:.4f}, EM={result['avg_em']:.4f}, "
              f"Latency={result['avg_total_ms']:.0f}ms")
        print(f"    Routing: {result.get('routing_pcts', {})}")

    return results


def print_summary_table(all_results: dict):
    """Print a formatted comparison table across datasets."""
    methods = set()
    for dataset_results in all_results.values():
        methods.update(dataset_results.keys())

    methods = sorted(methods)
    datasets = list(all_results.keys())

    print(f"\n{'='*80}")
    print("CROSS-DATASET EVALUATION SUMMARY")
    print(f"{'='*80}")

    # Header
    header = f"{'Method':<20}"
    for ds in datasets:
        header += f" | {ds:^22}"
    print(header)

    subheader = f"{'':20}"
    for _ in datasets:
        subheader += f" | {'F1':>6} {'EM':>6} {'ms':>6}"
    print(subheader)
    print("-" * len(header))

    # Rows
    for method in methods:
        row = f"{method:<20}"
        for ds in datasets:
            r = all_results[ds].get(method)
            if r:
                row += f" | {r['avg_f1']:6.4f} {r['avg_em']:6.4f} {r['avg_total_ms']:6.0f}"
            else:
                row += f" | {'---':>6} {'---':>6} {'---':>6}"
        print(row)

    print(f"{'='*80}")


def generate_latex_table(all_results: dict, caption: str = "") -> str:
    """Generate LaTeX table for cross-dataset results."""
    methods = set()
    for dataset_results in all_results.values():
        methods.update(dataset_results.keys())

    methods = sorted(methods)
    datasets = list(all_results.keys())
    n_datasets = len(datasets)

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{" + (caption or "Cross-dataset evaluation results.") + "}")
    lines.append(r"\label{tab:cross_dataset}")

    col_spec = "l" + "cc" * n_datasets
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")

    # Header
    header = r"Method"
    for ds in datasets:
        header += f" & \\multicolumn{{2}}{{c}}{{{ds}}}"
    header += r" \\"
    lines.append(header)

    subheader = ""
    for _ in datasets:
        subheader += r" & F1 & EM"
    subheader += r" \\"
    lines.append(subheader)
    lines.append(r"\midrule")

    # Data rows
    for method in methods:
        row = method.replace("_", r"\_")
        for ds in datasets:
            r = all_results[ds].get(method)
            if r:
                row += f" & {r['avg_f1']:.3f} & {r['avg_em']:.3f}"
            else:
                row += " & --- & ---"
        row += r" \\"
        lines.append(f"  {row}")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Cross-dataset evaluation for generalizability"
    )
    parser.add_argument(
        "--exp-dir", type=str, default="5k_v2",
        help="Experiment directory with trained router"
    )
    parser.add_argument(
        "--datasets", nargs="+",
        default=["hotpotqa", "2wikimultihopqa", "musique"],
        help="Datasets to evaluate on"
    )
    parser.add_argument(
        "--samples", type=int, default=200,
        help="Samples per dataset"
    )
    parser.add_argument(
        "--skip-llm", action="store_true",
        help="Retrieval-only mode (no LLM generation, fast)"
    )
    parser.add_argument(
        "--save-dir", type=str, default=None,
        help="Directory to save results (default: experiments/{exp-dir}/cross_dataset/)"
    )

    args = parser.parse_args()

    # Load router
    router = load_router(args.exp_dir)

    # Output directory
    if args.save_dir:
        save_dir = Path(args.save_dir)
    else:
        save_dir = EXPERIMENTS_DIR / args.exp_dir / "cross_dataset"
    save_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}
    all_metadata = {
        "exp_dir": args.exp_dir,
        "samples_per_dataset": args.samples,
        "skip_llm": args.skip_llm,
        "datasets": args.datasets,
    }

    for dataset_name in args.datasets:
        if dataset_name not in DATASET_LOADERS:
            print(f"WARNING: Unknown dataset '{dataset_name}', skipping")
            continue

        print(f"\n{'#'*60}")
        print(f"Loading {dataset_name} (n={args.samples})...")
        print(f"{'#'*60}")

        # Load dataset
        loader = DATASET_LOADERS[dataset_name]
        samples = loader(split="validation", num_samples=args.samples)
        print(f"Loaded {len(samples)} samples from {dataset_name}")

        # Extract corpus and build RAG
        corpus = get_corpus_from_samples(samples)
        collection_name = f"cross_eval_{dataset_name}"

        vector_rag, graph_rag, hybrid_rag = build_rag_systems(
            corpus, collection_name
        )

        # Evaluate
        dataset_results = evaluate_dataset(
            dataset_name=dataset_name,
            samples=samples,
            vector_rag=vector_rag,
            graph_rag=graph_rag,
            hybrid_rag=hybrid_rag,
            router=router,
            skip_llm=args.skip_llm,
        )

        all_results[dataset_name] = dataset_results

        # Save per-dataset results
        ds_output = {
            "dataset": dataset_name,
            "n_samples": len(samples),
            "results": {
                name: {
                    k: v for k, v in r.items()
                    if k != "per_sample"  # Exclude verbose per-sample data from summary
                }
                for name, r in dataset_results.items()
            },
        }
        ds_path = save_dir / f"results_{dataset_name}.json"
        with open(ds_path, "w") as f:
            json.dump(ds_output, f, indent=2)
        print(f"\nSaved: {ds_path}")

    # Print summary
    print_summary_table(all_results)

    # Generate LaTeX
    latex = generate_latex_table(
        {ds: {m: {k: v for k, v in r.items() if k != "per_sample"}
              for m, r in results.items()}
         for ds, results in all_results.items()},
        caption="Cross-dataset evaluation: F1 and EM on three multi-hop QA benchmarks."
    )

    # Save everything
    summary = {
        "metadata": all_metadata,
        "results": {
            ds: {
                method: {k: v for k, v in r.items() if k != "per_sample"}
                for method, r in results.items()
            }
            for ds, results in all_results.items()
        },
        "latex_table": latex,
    }

    summary_path = save_dir / "cross_dataset_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nFull summary saved: {summary_path}")

    latex_path = save_dir / "cross_dataset_table.tex"
    with open(latex_path, "w") as f:
        f.write("% Auto-generated cross-dataset evaluation table\n\n")
        f.write(latex)
    print(f"LaTeX table saved: {latex_path}")


if __name__ == "__main__":
    main()
