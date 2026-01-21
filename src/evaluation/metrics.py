"""Evaluation metrics for RAG pipeline comparison."""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np
from collections import defaultdict

from src.common.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RAGMetrics:
    """Container for all RAG evaluation metrics."""

    # Accuracy metrics
    exact_match: float = 0.0
    f1_score: float = 0.0
    precision: float = 0.0
    recall: float = 0.0

    # Text similarity metrics
    rouge_1: float = 0.0
    rouge_2: float = 0.0
    rouge_l: float = 0.0

    # Latency metrics (milliseconds)
    total_latency_mean: float = 0.0
    total_latency_std: float = 0.0
    retrieval_latency_mean: float = 0.0
    generation_latency_mean: float = 0.0

    # Cost metrics
    total_cost_usd: float = 0.0
    avg_cost_per_query: float = 0.0

    # Token usage
    avg_prompt_tokens: float = 0.0
    avg_completion_tokens: float = 0.0

    # Multi-hop specific
    multi_hop_accuracy: float = 0.0
    single_hop_accuracy: float = 0.0

    # Additional metadata
    num_queries: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


def normalize_answer(text: str) -> str:
    """Normalize answer text for comparison."""
    import re
    import string

    # Lowercase
    text = text.lower()

    # Remove articles
    text = re.sub(r"\b(a|an|the)\b", " ", text)

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Remove extra whitespace
    text = " ".join(text.split())

    return text


def calculate_exact_match(prediction: str, ground_truth: str) -> float:
    """Calculate exact match score (0 or 1)."""
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def calculate_f1(prediction: str, ground_truth: str) -> Tuple[float, float, float]:
    """
    Calculate token-level F1 score.

    Returns:
        Tuple of (f1, precision, recall)
    """
    pred_tokens = set(normalize_answer(prediction).split())
    truth_tokens = set(normalize_answer(ground_truth).split())

    if not pred_tokens or not truth_tokens:
        return 0.0, 0.0, 0.0

    common = pred_tokens & truth_tokens

    if not common:
        return 0.0, 0.0, 0.0

    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(truth_tokens)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return f1, precision, recall


def calculate_rouge(prediction: str, ground_truth: str) -> Dict[str, float]:
    """
    Calculate ROUGE scores.

    Returns:
        Dict with rouge-1, rouge-2, rouge-l scores
    """
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores = scorer.score(ground_truth, prediction)

        return {
            "rouge_1": scores["rouge1"].fmeasure,
            "rouge_2": scores["rouge2"].fmeasure,
            "rouge_l": scores["rougeL"].fmeasure,
        }
    except ImportError:
        logger.warning("rouge_score not installed. Skipping ROUGE calculation.")
        return {"rouge_1": 0.0, "rouge_2": 0.0, "rouge_l": 0.0}


def calculate_semantic_similarity(
    prediction: str,
    ground_truth: str,
    embedding_model=None,
) -> float:
    """Calculate semantic similarity using embeddings."""
    if embedding_model is None:
        return 0.0

    pred_emb = embedding_model.embed_query(prediction)
    truth_emb = embedding_model.embed_query(ground_truth)

    # Cosine similarity
    similarity = np.dot(pred_emb, truth_emb) / (
        np.linalg.norm(pred_emb) * np.linalg.norm(truth_emb) + 1e-8
    )

    return float(similarity)


def calculate_accuracy(
    predictions: List[str],
    ground_truths: List[str],
    metric: str = "f1",
) -> float:
    """
    Calculate overall accuracy across multiple predictions.

    Args:
        predictions: List of predicted answers
        ground_truths: List of ground truth answers
        metric: "exact", "f1", or "contains"

    Returns:
        Average accuracy score
    """
    if len(predictions) != len(ground_truths):
        raise ValueError("Number of predictions must match ground truths")

    scores = []

    for pred, truth in zip(predictions, ground_truths):
        if metric == "exact":
            scores.append(calculate_exact_match(pred, truth))
        elif metric == "f1":
            f1, _, _ = calculate_f1(pred, truth)
            scores.append(f1)
        elif metric == "contains":
            # Check if ground truth is contained in prediction
            scores.append(float(normalize_answer(truth) in normalize_answer(pred)))
        else:
            raise ValueError(f"Unknown metric: {metric}")

    return np.mean(scores) if scores else 0.0


def calculate_latency_stats(latencies: List[float]) -> Dict[str, float]:
    """
    Calculate latency statistics.

    Args:
        latencies: List of latency values in milliseconds

    Returns:
        Dict with mean, std, p50, p90, p99 latencies
    """
    if not latencies:
        return {
            "mean": 0.0,
            "std": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p99": 0.0,
            "min": 0.0,
            "max": 0.0,
        }

    arr = np.array(latencies)

    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p99": float(np.percentile(arr, 99)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def statistical_significance_test(
    scores_a: List[float],
    scores_b: List[float],
    test: str = "ttest",
) -> Dict[str, float]:
    """
    Test statistical significance between two sets of scores.

    Args:
        scores_a: Scores from system A
        scores_b: Scores from system B
        test: "ttest" (paired t-test) or "wilcoxon" (Wilcoxon signed-rank)

    Returns:
        Dict with statistic, p_value, and effect_size
    """
    from scipy import stats

    if len(scores_a) != len(scores_b):
        raise ValueError("Score lists must have same length for paired test")

    if len(scores_a) < 2:
        return {"statistic": 0.0, "p_value": 1.0, "effect_size": 0.0}

    scores_a = np.array(scores_a)
    scores_b = np.array(scores_b)

    if test == "ttest":
        statistic, p_value = stats.ttest_rel(scores_a, scores_b)
    elif test == "wilcoxon":
        statistic, p_value = stats.wilcoxon(scores_a, scores_b)
    else:
        raise ValueError(f"Unknown test: {test}")

    # Cohen's d effect size
    diff = scores_a - scores_b
    effect_size = np.mean(diff) / (np.std(diff) + 1e-8)

    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "effect_size": float(effect_size),
        "mean_a": float(np.mean(scores_a)),
        "mean_b": float(np.mean(scores_b)),
        "significant": p_value < 0.05,
    }


class MetricsCalculator:
    """
    Comprehensive metrics calculator for RAG evaluation.

    Computes all metrics from raw results and provides summary statistics.
    """

    def __init__(self, embedding_model=None):
        self.embedding_model = embedding_model
        self.results = []

    def add_result(
        self,
        prediction: str,
        ground_truth: str,
        latency_ms: float,
        cost_usd: float = 0.0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        is_multi_hop: bool = False,
        metadata: Optional[Dict] = None,
    ):
        """Add a single query result."""
        # Calculate per-query metrics
        exact = calculate_exact_match(prediction, ground_truth)
        f1, precision, recall = calculate_f1(prediction, ground_truth)
        rouge = calculate_rouge(prediction, ground_truth)

        self.results.append({
            "prediction": prediction,
            "ground_truth": ground_truth,
            "exact_match": exact,
            "f1": f1,
            "precision": precision,
            "recall": recall,
            **rouge,
            "latency_ms": latency_ms,
            "cost_usd": cost_usd,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "is_multi_hop": is_multi_hop,
            "metadata": metadata or {},
        })

    def compute_summary(self) -> RAGMetrics:
        """Compute summary metrics from all results."""
        if not self.results:
            return RAGMetrics()

        # Aggregate metrics
        metrics = RAGMetrics(
            exact_match=np.mean([r["exact_match"] for r in self.results]),
            f1_score=np.mean([r["f1"] for r in self.results]),
            precision=np.mean([r["precision"] for r in self.results]),
            recall=np.mean([r["recall"] for r in self.results]),
            rouge_1=np.mean([r["rouge_1"] for r in self.results]),
            rouge_2=np.mean([r["rouge_2"] for r in self.results]),
            rouge_l=np.mean([r["rouge_l"] for r in self.results]),
            total_latency_mean=np.mean([r["latency_ms"] for r in self.results]),
            total_latency_std=np.std([r["latency_ms"] for r in self.results]),
            total_cost_usd=sum(r["cost_usd"] for r in self.results),
            avg_cost_per_query=np.mean([r["cost_usd"] for r in self.results]),
            avg_prompt_tokens=np.mean([r["prompt_tokens"] for r in self.results]),
            avg_completion_tokens=np.mean([r["completion_tokens"] for r in self.results]),
            num_queries=len(self.results),
        )

        # Multi-hop vs single-hop breakdown
        multi_hop = [r for r in self.results if r["is_multi_hop"]]
        single_hop = [r for r in self.results if not r["is_multi_hop"]]

        if multi_hop:
            metrics.multi_hop_accuracy = np.mean([r["f1"] for r in multi_hop])
        if single_hop:
            metrics.single_hop_accuracy = np.mean([r["f1"] for r in single_hop])

        return metrics

    def get_detailed_results(self) -> List[Dict]:
        """Get all detailed results."""
        return self.results
