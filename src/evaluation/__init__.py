"""
Evaluation Framework for RAG Pipeline Comparison

Provides metrics, benchmarking, and analysis tools for comparing
Vector RAG vs GraphRAG performance on multi-hop reasoning tasks.
"""

from src.evaluation.metrics import (
    RAGMetrics,
    calculate_accuracy,
    calculate_f1,
    calculate_rouge,
    calculate_latency_stats,
)
from src.evaluation.benchmark import Benchmark, BenchmarkResult, Query
from src.evaluation.analyzer import ResultAnalyzer

__all__ = [
    "RAGMetrics",
    "calculate_accuracy",
    "calculate_f1",
    "calculate_rouge",
    "calculate_latency_stats",
    "Benchmark",
    "BenchmarkResult",
    "Query",
    "ResultAnalyzer",
]
