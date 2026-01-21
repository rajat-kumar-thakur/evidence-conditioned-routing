"""Result analysis and visualization for RAG experiments."""

from pathlib import Path
from typing import List, Dict, Any, Optional
import json

from src.common.logger import get_logger
from src.evaluation.benchmark import BenchmarkResult, QueryResult
from src.evaluation.metrics import calculate_f1

logger = get_logger(__name__)


class ResultAnalyzer:
    """
    Analyzer for comparing and visualizing RAG benchmark results.

    Provides:
    - Query-by-query comparison
    - Error analysis
    - Visualization generation
    - Report generation
    """

    def __init__(self, results: List[BenchmarkResult]):
        """
        Initialize analyzer with results.

        Args:
            results: List of benchmark results to analyze
        """
        self.results = {r.pipeline_name: r for r in results}

    @classmethod
    def load_results(cls, results_dir: Path) -> "ResultAnalyzer":
        """Load all results from a directory."""
        results = []
        for path in Path(results_dir).glob("*.json"):
            try:
                with open(path) as f:
                    data = json.load(f)
                # Reconstruct BenchmarkResult (simplified)
                from src.evaluation.metrics import RAGMetrics
                from src.evaluation.benchmark import Query, QueryResult

                metrics = RAGMetrics(**data.get("metrics", {}))
                query_results = []

                for qr_data in data.get("query_results", []):
                    query = Query(
                        question=qr_data["question"],
                        ground_truth=qr_data["ground_truth"],
                        query_id=qr_data.get("query_id", ""),
                        category=qr_data.get("category", "general"),
                        num_hops=qr_data.get("num_hops", 1),
                    )
                    qr = QueryResult(
                        query=query,
                        prediction=qr_data["prediction"],
                        latency_ms=qr_data.get("latency_ms", 0),
                        cost_usd=qr_data.get("cost_usd", 0),
                    )
                    query_results.append(qr)

                result = BenchmarkResult(
                    pipeline_name=data["pipeline_name"],
                    metrics=metrics,
                    query_results=query_results,
                    config=data.get("config", {}),
                    timestamp=data.get("timestamp", ""),
                    duration_seconds=data.get("duration_seconds", 0),
                )
                results.append(result)
            except Exception as e:
                logger.warning(f"Failed to load {path}: {e}")

        return cls(results)

    def query_comparison(self) -> List[Dict[str, Any]]:
        """
        Generate query-by-query comparison across all pipelines.

        Returns:
            List of comparison dicts for each query
        """
        # Get all unique query IDs
        all_queries = {}
        for result in self.results.values():
            for qr in result.query_results:
                all_queries[qr.query.query_id] = qr.query

        comparisons = []

        for query_id, query in all_queries.items():
            comparison = {
                "query_id": query_id,
                "question": query.question,
                "ground_truth": query.ground_truth,
                "category": query.category,
                "num_hops": query.num_hops,
                "predictions": {},
                "scores": {},
                "latencies": {},
            }

            for pipeline_name, result in self.results.items():
                for qr in result.query_results:
                    if qr.query.query_id == query_id:
                        comparison["predictions"][pipeline_name] = qr.prediction
                        f1, _, _ = calculate_f1(qr.prediction, query.ground_truth)
                        comparison["scores"][pipeline_name] = f1
                        comparison["latencies"][pipeline_name] = qr.latency_ms
                        break

            # Determine winner
            if comparison["scores"]:
                best_pipeline = max(comparison["scores"], key=comparison["scores"].get)
                comparison["winner"] = best_pipeline

            comparisons.append(comparison)

        return comparisons

    def error_analysis(self) -> Dict[str, Any]:
        """
        Analyze failure patterns for each pipeline.

        Returns:
            Error analysis report
        """
        analysis = {}

        for pipeline_name, result in self.results.items():
            errors = {
                "total_queries": len(result.query_results),
                "failed_queries": [],
                "low_score_queries": [],
                "by_category": {},
                "by_num_hops": {},
            }

            for qr in result.query_results:
                f1, _, _ = calculate_f1(qr.prediction, qr.query.ground_truth)

                # Track by category
                cat = qr.query.category
                if cat not in errors["by_category"]:
                    errors["by_category"][cat] = {"count": 0, "total_f1": 0}
                errors["by_category"][cat]["count"] += 1
                errors["by_category"][cat]["total_f1"] += f1

                # Track by num_hops
                hops = qr.query.num_hops
                if hops not in errors["by_num_hops"]:
                    errors["by_num_hops"][hops] = {"count": 0, "total_f1": 0}
                errors["by_num_hops"][hops]["count"] += 1
                errors["by_num_hops"][hops]["total_f1"] += f1

                # Track failures
                if f1 == 0:
                    errors["failed_queries"].append({
                        "query_id": qr.query.query_id,
                        "question": qr.query.question,
                        "expected": qr.query.ground_truth,
                        "got": qr.prediction,
                    })
                elif f1 < 0.5:
                    errors["low_score_queries"].append({
                        "query_id": qr.query.query_id,
                        "question": qr.query.question,
                        "f1": f1,
                    })

            # Calculate averages
            for cat_data in errors["by_category"].values():
                cat_data["avg_f1"] = cat_data["total_f1"] / cat_data["count"]
            for hop_data in errors["by_num_hops"].values():
                hop_data["avg_f1"] = hop_data["total_f1"] / hop_data["count"]

            analysis[pipeline_name] = errors

        return analysis

    def generate_plots(self, output_dir: Path):
        """Generate visualization plots."""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            logger.warning("matplotlib/seaborn not installed. Skipping plots.")
            return

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. F1 Score comparison bar chart
        fig, ax = plt.subplots(figsize=(10, 6))
        pipeline_names = list(self.results.keys())
        f1_scores = [r.metrics.f1_score for r in self.results.values()]

        bars = ax.bar(pipeline_names, f1_scores, color=["#2ecc71", "#3498db"])
        ax.set_ylabel("F1 Score")
        ax.set_title("F1 Score Comparison")
        ax.set_ylim(0, 1)

        for bar, score in zip(bars, f1_scores):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                   f'{score:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(output_dir / "f1_comparison.png", dpi=150)
        plt.close()

        # 2. Latency comparison
        fig, ax = plt.subplots(figsize=(10, 6))
        latencies = [r.metrics.total_latency_mean for r in self.results.values()]

        bars = ax.bar(pipeline_names, latencies, color=["#2ecc71", "#3498db"])
        ax.set_ylabel("Latency (ms)")
        ax.set_title("Average Latency Comparison")

        for bar, lat in zip(bars, latencies):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                   f'{lat:.1f}ms', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(output_dir / "latency_comparison.png", dpi=150)
        plt.close()

        # 3. Multi-hop vs Single-hop accuracy
        fig, ax = plt.subplots(figsize=(12, 6))
        x = range(len(pipeline_names))
        width = 0.35

        single_hop = [r.metrics.single_hop_accuracy for r in self.results.values()]
        multi_hop = [r.metrics.multi_hop_accuracy for r in self.results.values()]

        bars1 = ax.bar([i - width/2 for i in x], single_hop, width, label='Single-hop', color='#2ecc71')
        bars2 = ax.bar([i + width/2 for i in x], multi_hop, width, label='Multi-hop', color='#e74c3c')

        ax.set_ylabel('F1 Score')
        ax.set_title('Single-hop vs Multi-hop Query Performance')
        ax.set_xticks(x)
        ax.set_xticklabels(pipeline_names)
        ax.legend()
        ax.set_ylim(0, 1)

        plt.tight_layout()
        plt.savefig(output_dir / "hop_comparison.png", dpi=150)
        plt.close()

        logger.info(f"Saved plots to {output_dir}")

    def generate_report(self, output_path: Path) -> str:
        """
        Generate a markdown report comparing all pipelines.

        Args:
            output_path: Path to save the report

        Returns:
            Report content as string
        """
        lines = [
            "# RAG Pipeline Comparison Report",
            "",
            f"Generated: {__import__('datetime').datetime.now().isoformat()}",
            "",
            "## Summary",
            "",
            "| Pipeline | F1 Score | Exact Match | Latency (ms) | Cost ($) |",
            "|----------|----------|-------------|--------------|----------|",
        ]

        for name, result in self.results.items():
            m = result.metrics
            lines.append(
                f"| {name} | {m.f1_score:.3f} | {m.exact_match:.3f} | "
                f"{m.total_latency_mean:.1f} | {m.total_cost_usd:.4f} |"
            )

        lines.extend([
            "",
            "## Multi-hop vs Single-hop Performance",
            "",
            "| Pipeline | Single-hop F1 | Multi-hop F1 | Difference |",
            "|----------|---------------|--------------|------------|",
        ])

        for name, result in self.results.items():
            m = result.metrics
            diff = m.multi_hop_accuracy - m.single_hop_accuracy
            lines.append(
                f"| {name} | {m.single_hop_accuracy:.3f} | "
                f"{m.multi_hop_accuracy:.3f} | {diff:+.3f} |"
            )

        # Error analysis section
        error_analysis = self.error_analysis()

        lines.extend([
            "",
            "## Error Analysis",
            "",
        ])

        for pipeline_name, errors in error_analysis.items():
            lines.extend([
                f"### {pipeline_name}",
                "",
                f"- Total queries: {errors['total_queries']}",
                f"- Complete failures (F1=0): {len(errors['failed_queries'])}",
                f"- Low scores (F1<0.5): {len(errors['low_score_queries'])}",
                "",
                "**Performance by query category:**",
                "",
            ])

            for cat, data in errors["by_category"].items():
                lines.append(f"- {cat}: {data['avg_f1']:.3f} (n={data['count']})")

            lines.extend([
                "",
                "**Performance by reasoning hops:**",
                "",
            ])

            for hops, data in sorted(errors["by_num_hops"].items()):
                lines.append(f"- {hops}-hop: {data['avg_f1']:.3f} (n={data['count']})")

            lines.append("")

        # Query-by-query failures
        lines.extend([
            "## Notable Failures",
            "",
        ])

        for pipeline_name, errors in error_analysis.items():
            if errors["failed_queries"]:
                lines.extend([
                    f"### {pipeline_name} - Failed Queries",
                    "",
                ])
                for fail in errors["failed_queries"][:5]:  # Show top 5
                    lines.extend([
                        f"**Q:** {fail['question']}",
                        f"**Expected:** {fail['expected']}",
                        f"**Got:** {fail['got'][:200]}...",
                        "",
                    ])

        report = "\n".join(lines)

        # Save report
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(report)

        logger.info(f"Saved report to {output_path}")

        return report
