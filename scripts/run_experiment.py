#!/usr/bin/env python3
"""
Command-line script to run RAG experiments.

Usage:
    python scripts/run_experiment.py --pipeline vector --config configs/default_experiment.yaml
    python scripts/run_experiment.py --pipeline graph --queries data/queries/sample_queries.json
    python scripts/run_experiment.py --compare results/vector_rag.json results/graph_rag.json
"""

import argparse
import json
from pathlib import Path
from dotenv import load_dotenv

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.common.config import get_config, ExperimentConfig
from src.common.logger import setup_logging
from src.common.embeddings import EmbeddingModel
from src.common.llm import LLMClient
from src.common.data_loader import DataLoader, Document
from src.vector_rag import VectorRAGPipeline
from src.graph_rag import GraphRAGPipeline, SpacyExtractor
from src.evaluation import Benchmark, ResultAnalyzer


def run_vector_rag(config, exp_config, queries, data_dir):
    """Run Vector RAG experiment."""
    logger = setup_logging(level="INFO", experiment_name="vector_rag")

    # Create components
    if config.openai_api_key:
        embedding_model = EmbeddingModel.create(
            provider="openai",
            api_key=config.openai_api_key,
        )
        llm_client = LLMClient.create(
            provider="openai",
            api_key=config.openai_api_key,
            model=exp_config.llm_model,
        )
    else:
        embedding_model = EmbeddingModel.create(
            provider="sentence-transformers",
        )
        llm_client = LLMClient.create(
            provider="anthropic",
            api_key=config.anthropic_api_key,
        )

    # Create pipeline
    pipeline = VectorRAGPipeline(
        embedding_model=embedding_model,
        llm_client=llm_client,
        chunk_size=exp_config.chunk_size,
        top_k=exp_config.top_k,
    )

    # Ingest documents
    if data_dir.exists():
        pipeline.ingest_from_directory(data_dir)
    else:
        # Use sample document
        sample = Document(content="Sample document for testing.")
        pipeline.ingest_documents([sample])

    # Run benchmark
    benchmark = Benchmark(queries=queries, num_runs=1)
    result = benchmark.run(
        pipeline=pipeline,
        pipeline_name="vector_rag",
        config=exp_config.__dict__,
    )

    return result


def run_graph_rag(config, exp_config, queries, data_dir):
    """Run GraphRAG experiment."""
    logger = setup_logging(level="INFO", experiment_name="graph_rag")

    # Create components
    entity_extractor = SpacyExtractor()

    if config.openai_api_key:
        llm_client = LLMClient.create(
            provider="openai",
            api_key=config.openai_api_key,
            model=exp_config.llm_model,
        )
        embedding_model = EmbeddingModel.create(
            provider="openai",
            api_key=config.openai_api_key,
        )
    else:
        llm_client = LLMClient.create(
            provider="anthropic",
            api_key=config.anthropic_api_key,
        )
        embedding_model = EmbeddingModel.create(
            provider="sentence-transformers",
        )

    # Create pipeline
    pipeline = GraphRAGPipeline(
        entity_extractor=entity_extractor,
        llm_client=llm_client,
        embedding_model=embedding_model,
        max_hops=exp_config.max_hops,
    )

    # Ingest documents
    loader = DataLoader(data_dir)
    documents = loader.load_documents(pattern="**/*.txt")
    if documents:
        pipeline.ingest_documents(documents)
    else:
        sample = Document(content="Sample document for testing.")
        pipeline.ingest_documents([sample])

    # Run benchmark
    benchmark = Benchmark(queries=queries, num_runs=1)
    result = benchmark.run(
        pipeline=pipeline,
        pipeline_name="graph_rag",
        config=exp_config.__dict__,
    )

    return result


def compare_results(result_files):
    """Compare multiple result files."""
    from src.evaluation.benchmark import BenchmarkResult
    from src.evaluation.metrics import RAGMetrics

    results = []
    for path in result_files:
        with open(path) as f:
            data = json.load(f)
        # Simplified reconstruction
        print(f"Loaded: {data['pipeline_name']}")
        print(f"  F1: {data['metrics']['f1_score']:.3f}")
        print(f"  Multi-hop: {data['metrics']['multi_hop_accuracy']:.3f}")
        print(f"  Latency: {data['metrics']['total_latency_mean']:.1f}ms")


def main():
    parser = argparse.ArgumentParser(description="Run RAG experiments")
    parser.add_argument(
        "--pipeline",
        choices=["vector", "graph", "both"],
        help="Which pipeline to run",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default_experiment.yaml"),
        help="Experiment config file",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=Path("data/queries/sample_queries.json"),
        help="Queries file",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw"),
        help="Data directory",
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        type=Path,
        help="Compare result files",
    )

    args = parser.parse_args()

    # Load environment
    load_dotenv()
    config = get_config()

    if args.compare:
        compare_results(args.compare)
        return

    # Load experiment config
    exp_config = ExperimentConfig()

    # Load queries
    if args.queries.exists():
        queries = Benchmark.load_queries(args.queries)
    else:
        print(f"No queries file at {args.queries}")
        return

    # Run experiments
    if args.pipeline in ["vector", "both"]:
        print("\n" + "=" * 60)
        print("Running Vector RAG")
        print("=" * 60)
        result = run_vector_rag(config, exp_config, queries, args.data_dir)
        print(f"F1: {result.metrics.f1_score:.3f}")

    if args.pipeline in ["graph", "both"]:
        print("\n" + "=" * 60)
        print("Running GraphRAG")
        print("=" * 60)
        result = run_graph_rag(config, exp_config, queries, args.data_dir)
        print(f"F1: {result.metrics.f1_score:.3f}")


if __name__ == "__main__":
    main()
