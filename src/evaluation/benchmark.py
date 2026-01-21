"""Benchmarking framework for RAG pipeline evaluation."""

from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Callable
from dataclasses import dataclass, field
import json
import time
from datetime import datetime

from src.common.logger import get_logger, ExperimentLogger
from src.evaluation.metrics import MetricsCalculator, RAGMetrics, statistical_significance_test

logger = get_logger(__name__)


@dataclass
class Query:
    """A benchmark query with ground truth."""

    question: str
    ground_truth: str
    query_id: str = ""
    category: str = "general"  # e.g., "single_hop", "multi_hop", "comparison"
    difficulty: str = "medium"  # "easy", "medium", "hard"
    num_hops: int = 1  # Number of reasoning hops required
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.query_id:
            import hashlib
            self.query_id = hashlib.md5(self.question.encode()).hexdigest()[:8]


@dataclass
class QueryResult:
    """Result of running a query through a pipeline."""

    query: Query
    prediction: str
    latency_ms: float
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retrieved_context: str = ""
    pipeline_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkResult:
    """Complete benchmark results for a pipeline."""

    pipeline_name: str
    metrics: RAGMetrics
    query_results: List[QueryResult]
    config: Dict[str, Any]
    timestamp: str = ""
    duration_seconds: float = 0.0

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "pipeline_name": self.pipeline_name,
            "timestamp": self.timestamp,
            "duration_seconds": self.duration_seconds,
            "config": self.config,
            "metrics": {
                "exact_match": self.metrics.exact_match,
                "f1_score": self.metrics.f1_score,
                "precision": self.metrics.precision,
                "recall": self.metrics.recall,
                "rouge_1": self.metrics.rouge_1,
                "rouge_2": self.metrics.rouge_2,
                "rouge_l": self.metrics.rouge_l,
                "total_latency_mean": self.metrics.total_latency_mean,
                "total_latency_std": self.metrics.total_latency_std,
                "total_cost_usd": self.metrics.total_cost_usd,
                "multi_hop_accuracy": self.metrics.multi_hop_accuracy,
                "single_hop_accuracy": self.metrics.single_hop_accuracy,
                "num_queries": self.metrics.num_queries,
            },
            "query_results": [
                {
                    "query_id": qr.query.query_id,
                    "question": qr.query.question,
                    "ground_truth": qr.query.ground_truth,
                    "prediction": qr.prediction,
                    "category": qr.query.category,
                    "num_hops": qr.query.num_hops,
                    "latency_ms": qr.latency_ms,
                    "cost_usd": qr.cost_usd,
                }
                for qr in self.query_results
            ],
        }

    def save(self, path: Path):
        """Save results to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Saved benchmark results to {path}")


class Benchmark:
    """
    Benchmarking framework for comparing RAG pipelines.

    Usage:
        benchmark = Benchmark(queries)
        results = benchmark.run(pipeline, "vector_rag")
        benchmark.compare(results_a, results_b)
    """

    def __init__(
        self,
        queries: List[Query],
        num_runs: int = 1,
        use_wandb: bool = False,
        results_dir: Optional[Path] = None,
    ):
        """
        Initialize benchmark.

        Args:
            queries: List of benchmark queries
            num_runs: Number of times to run each query (for variance)
            use_wandb: Whether to log to Weights & Biases
            results_dir: Directory to save results
        """
        self.queries = queries
        self.num_runs = num_runs
        self.use_wandb = use_wandb

        from src.common.config import get_config
        config = get_config()
        self.results_dir = results_dir or config.results_dir

    def run(
        self,
        pipeline,
        pipeline_name: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> BenchmarkResult:
        """
        Run benchmark on a pipeline.

        Args:
            pipeline: RAG pipeline with a query() method
            pipeline_name: Name identifier for the pipeline
            config: Pipeline configuration for logging

        Returns:
            BenchmarkResult with all metrics and details
        """
        logger.info(f"Running benchmark on {pipeline_name} with {len(self.queries)} queries")
        start_time = time.perf_counter()

        calculator = MetricsCalculator()
        query_results = []

        for i, query in enumerate(self.queries):
            logger.debug(f"Query {i+1}/{len(self.queries)}: {query.question[:50]}...")

            # Run multiple times if needed
            latencies = []
            predictions = []
            costs = []
            last_response = None

            for run in range(self.num_runs):
                try:
                    response = pipeline.query(query.question)
                    last_response = response

                    latencies.append(response.total_latency_ms)
                    predictions.append(response.answer)

                    if hasattr(response, "llm_response") and response.llm_response:
                        costs.append(response.llm_response.cost_usd or 0.0)
                    else:
                        costs.append(0.0)

                except Exception as e:
                    logger.error(f"Query failed: {e}")
                    latencies.append(0.0)
                    predictions.append("")
                    costs.append(0.0)

            # Use mean latency, last prediction
            prediction = predictions[-1] if predictions else ""
            avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
            total_cost = sum(costs)

            # Get token counts from last response
            prompt_tokens = 0
            completion_tokens = 0
            if last_response and hasattr(last_response, "llm_response") and last_response.llm_response:
                prompt_tokens = last_response.llm_response.prompt_tokens
                completion_tokens = last_response.llm_response.completion_tokens

            # Add to calculator
            calculator.add_result(
                prediction=prediction,
                ground_truth=query.ground_truth,
                latency_ms=avg_latency,
                cost_usd=total_cost,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                is_multi_hop=(query.num_hops > 1),
                metadata={"query_id": query.query_id, "category": query.category},
            )

            # Store query result
            context = ""
            if last_response:
                if hasattr(last_response, "context"):
                    context = last_response.context
                elif hasattr(last_response, "retrieved_chunks"):
                    context = str(last_response.retrieved_chunks)

            query_results.append(
                QueryResult(
                    query=query,
                    prediction=prediction,
                    latency_ms=avg_latency,
                    cost_usd=total_cost,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    retrieved_context=context[:1000],  # Truncate for storage
                )
            )

        duration = time.perf_counter() - start_time
        metrics = calculator.compute_summary()

        result = BenchmarkResult(
            pipeline_name=pipeline_name,
            metrics=metrics,
            query_results=query_results,
            config=config or {},
            duration_seconds=duration,
        )

        # Save results
        results_path = self.results_dir / f"{pipeline_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        result.save(results_path)

        logger.info(
            f"Benchmark complete. F1: {metrics.f1_score:.3f}, "
            f"Latency: {metrics.total_latency_mean:.1f}ms, "
            f"Cost: ${metrics.total_cost_usd:.4f}"
        )

        return result

    def compare(
        self,
        result_a: BenchmarkResult,
        result_b: BenchmarkResult,
    ) -> Dict[str, Any]:
        """
        Compare two benchmark results with statistical significance testing.

        Args:
            result_a: First pipeline results
            result_b: Second pipeline results

        Returns:
            Comparison report with significance tests
        """
        # Extract per-query F1 scores for significance testing
        f1_a = []
        f1_b = []

        for qr_a in result_a.query_results:
            # Find matching query in result_b
            for qr_b in result_b.query_results:
                if qr_a.query.query_id == qr_b.query.query_id:
                    from src.evaluation.metrics import calculate_f1
                    f1_a_val, _, _ = calculate_f1(qr_a.prediction, qr_a.query.ground_truth)
                    f1_b_val, _, _ = calculate_f1(qr_b.prediction, qr_b.query.ground_truth)
                    f1_a.append(f1_a_val)
                    f1_b.append(f1_b_val)
                    break

        # Statistical significance
        sig_test = statistical_significance_test(f1_a, f1_b)

        comparison = {
            "pipeline_a": result_a.pipeline_name,
            "pipeline_b": result_b.pipeline_name,
            "metrics_comparison": {
                "f1_score": {
                    "a": result_a.metrics.f1_score,
                    "b": result_b.metrics.f1_score,
                    "difference": result_a.metrics.f1_score - result_b.metrics.f1_score,
                },
                "exact_match": {
                    "a": result_a.metrics.exact_match,
                    "b": result_b.metrics.exact_match,
                    "difference": result_a.metrics.exact_match - result_b.metrics.exact_match,
                },
                "latency_ms": {
                    "a": result_a.metrics.total_latency_mean,
                    "b": result_b.metrics.total_latency_mean,
                    "difference": result_a.metrics.total_latency_mean - result_b.metrics.total_latency_mean,
                },
                "cost_usd": {
                    "a": result_a.metrics.total_cost_usd,
                    "b": result_b.metrics.total_cost_usd,
                    "difference": result_a.metrics.total_cost_usd - result_b.metrics.total_cost_usd,
                },
                "multi_hop_accuracy": {
                    "a": result_a.metrics.multi_hop_accuracy,
                    "b": result_b.metrics.multi_hop_accuracy,
                    "difference": result_a.metrics.multi_hop_accuracy - result_b.metrics.multi_hop_accuracy,
                },
            },
            "statistical_significance": sig_test,
            "winner": self._determine_winner(result_a, result_b, sig_test),
        }

        return comparison

    def _determine_winner(
        self,
        result_a: BenchmarkResult,
        result_b: BenchmarkResult,
        sig_test: Dict,
    ) -> Dict[str, str]:
        """Determine winner for each metric."""
        winners = {}

        # F1 Score (higher is better)
        if sig_test["significant"]:
            winners["f1_score"] = (
                result_a.pipeline_name
                if result_a.metrics.f1_score > result_b.metrics.f1_score
                else result_b.pipeline_name
            )
        else:
            winners["f1_score"] = "tie (not significant)"

        # Latency (lower is better)
        latency_diff = abs(result_a.metrics.total_latency_mean - result_b.metrics.total_latency_mean)
        if latency_diff > 50:  # >50ms difference
            winners["latency"] = (
                result_a.pipeline_name
                if result_a.metrics.total_latency_mean < result_b.metrics.total_latency_mean
                else result_b.pipeline_name
            )
        else:
            winners["latency"] = "tie"

        # Cost (lower is better)
        if result_a.metrics.total_cost_usd < result_b.metrics.total_cost_usd * 0.9:
            winners["cost"] = result_a.pipeline_name
        elif result_b.metrics.total_cost_usd < result_a.metrics.total_cost_usd * 0.9:
            winners["cost"] = result_b.pipeline_name
        else:
            winners["cost"] = "tie"

        # Multi-hop (higher is better)
        if result_a.metrics.multi_hop_accuracy > result_b.metrics.multi_hop_accuracy + 0.05:
            winners["multi_hop"] = result_a.pipeline_name
        elif result_b.metrics.multi_hop_accuracy > result_a.metrics.multi_hop_accuracy + 0.05:
            winners["multi_hop"] = result_b.pipeline_name
        else:
            winners["multi_hop"] = "tie"

        return winners

    @classmethod
    def load_queries(cls, path: Path) -> List[Query]:
        """Load queries from a JSON file."""
        path = Path(path)
        with open(path) as f:
            data = json.load(f)

        queries = []
        for item in data:
            queries.append(
                Query(
                    question=item["question"],
                    ground_truth=item["ground_truth"],
                    query_id=item.get("query_id", ""),
                    category=item.get("category", "general"),
                    difficulty=item.get("difficulty", "medium"),
                    num_hops=item.get("num_hops", 1),
                    metadata=item.get("metadata", {}),
                )
            )

        return queries

    @classmethod
    def save_queries(cls, queries: List[Query], path: Path):
        """Save queries to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = [
            {
                "query_id": q.query_id,
                "question": q.question,
                "ground_truth": q.ground_truth,
                "category": q.category,
                "difficulty": q.difficulty,
                "num_hops": q.num_hops,
                "metadata": q.metadata,
            }
            for q in queries
        ]

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Saved {len(queries)} queries to {path}")
