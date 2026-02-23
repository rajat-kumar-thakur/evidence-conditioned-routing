"""
Baseline routing strategies for comparison with AdaptiveRAG.

All baselines implement the same interface: given a query, return a routing decision.
"""
import numpy as np
from typing import List, Tuple, Dict, Any, Optional


# Routing method constants
METHOD_VECTOR = "VECTOR"
METHOD_GRAPH = "GRAPH"
METHOD_HYBRID = "HYBRID"


class AlwaysVectorBaseline:
    """Always route to Vector RAG."""

    name = "Always-Vector"

    def route(self, query: str) -> str:
        return METHOD_VECTOR

    def route_batch(self, queries: List[str]) -> List[str]:
        return [METHOD_VECTOR] * len(queries)


class AlwaysGraphBaseline:
    """Always route to Graph RAG."""

    name = "Always-Graph"

    def route(self, query: str) -> str:
        return METHOD_GRAPH

    def route_batch(self, queries: List[str]) -> List[str]:
        return [METHOD_GRAPH] * len(queries)


class AlwaysHybridBaseline:
    """Always route to Hybrid RAG."""

    name = "Always-Hybrid"

    def route(self, query: str) -> str:
        return METHOD_HYBRID

    def route_batch(self, queries: List[str]) -> List[str]:
        return [METHOD_HYBRID] * len(queries)


class MajorityClassBaseline:
    """Always predict the majority class (VECTOR). Exposes accuracy vs macro F1."""

    name = "Majority-Class"

    def route(self, query: str) -> str:
        return METHOD_VECTOR

    def route_batch(self, queries: List[str]) -> List[str]:
        return [METHOD_VECTOR] * len(queries)


class RandomBaseline:
    """Route randomly, proportional to training label distribution."""

    name = "Random"

    def __init__(self, class_distribution: Dict[str, float] = None, seed: int = 42):
        """
        Args:
            class_distribution: Dict mapping class name to probability.
                                Defaults to observed 80/15/5 split.
            seed: Random seed for reproducibility.
        """
        if class_distribution is None:
            class_distribution = {
                METHOD_VECTOR: 0.80,
                METHOD_GRAPH: 0.15,
                METHOD_HYBRID: 0.05
            }
        self.classes = list(class_distribution.keys())
        self.probs = np.array([class_distribution[c] for c in self.classes])
        self.probs = self.probs / self.probs.sum()  # Normalize
        self.rng = np.random.RandomState(seed)

    def route(self, query: str) -> str:
        idx = self.rng.choice(len(self.classes), p=self.probs)
        return self.classes[idx]

    def route_batch(self, queries: List[str]) -> List[str]:
        indices = self.rng.choice(len(self.classes), size=len(queries), p=self.probs)
        return [self.classes[i] for i in indices]


class OracleBaseline:
    """
    Oracle routing: pick whichever method actually achieves the highest F1.
    Requires pre-computed F1 scores for all methods per sample.
    This represents the theoretical upper bound for any router.
    """

    name = "Oracle"

    def __init__(self, sample_scores: List[Dict[str, float]] = None):
        """
        Args:
            sample_scores: List of dicts with keys 'vector_f1', 'graph_f1', 'hybrid_f1'.
        """
        self.sample_scores = sample_scores or []
        self._index = 0

    def route_from_scores(self, vector_f1: float, graph_f1: float, hybrid_f1: float) -> str:
        """Route based on pre-computed F1 scores."""
        scores = {
            METHOD_VECTOR: vector_f1,
            METHOD_GRAPH: graph_f1,
            METHOD_HYBRID: hybrid_f1
        }
        return max(scores, key=scores.get)

    def route_batch_from_scores(
        self, scores: List[Dict[str, float]]
    ) -> List[str]:
        """Route a batch using pre-computed scores."""
        decisions = []
        for s in scores:
            decisions.append(self.route_from_scores(
                s["vector_f1"], s["graph_f1"], s["hybrid_f1"]
            ))
        return decisions


class HeuristicBaseline:
    """
    Rule-based routing using query linguistic features.

    Rules:
    - If query has >= 2 named entities AND contains bridge/comparison indicators → GRAPH
    - If query has comparison keywords → HYBRID
    - Otherwise → VECTOR
    """

    name = "Heuristic"

    def __init__(self):
        self._nlp = None
        self.comparison_keywords = {
            "same", "both", "difference", "different", "compare",
            "or", "whereas", "while", "between"
        }

    def _ensure_nlp(self):
        if self._nlp is None:
            import spacy
            from .config import SPACY_MODEL
            self._nlp = spacy.load(SPACY_MODEL)

    def route(self, query: str) -> str:
        self._ensure_nlp()
        doc = self._nlp(query)

        entity_count = len(doc.ents)
        has_bridge = any(t.dep_ in {"relcl", "acl"} for t in doc)
        query_lower = query.lower()
        has_comparison = any(kw in query_lower for kw in self.comparison_keywords)

        # Multi-hop indicator: multiple entities + bridge dependency
        if entity_count >= 2 and has_bridge:
            return METHOD_GRAPH

        # Comparison queries benefit from both retrieval methods
        if has_comparison:
            return METHOD_HYBRID

        # Default to cheaper Vector RAG
        return METHOD_VECTOR

    def route_batch(self, queries: List[str]) -> List[str]:
        self._ensure_nlp()
        decisions = []
        for doc in self._nlp.pipe(queries, batch_size=64):
            query_text = doc.text
            entity_count = len(doc.ents)
            has_bridge = any(t.dep_ in {"relcl", "acl"} for t in doc)
            query_lower = query_text.lower()
            has_comparison = any(kw in query_lower for kw in self.comparison_keywords)

            if entity_count >= 2 and has_bridge:
                decisions.append(METHOD_GRAPH)
            elif has_comparison:
                decisions.append(METHOD_HYBRID)
            else:
                decisions.append(METHOD_VECTOR)

        return decisions


def get_all_baselines(
    class_distribution: Dict[str, float] = None,
    seed: int = 42
) -> List:
    """Return instances of all non-oracle baselines."""
    return [
        AlwaysVectorBaseline(),
        AlwaysGraphBaseline(),
        AlwaysHybridBaseline(),
        MajorityClassBaseline(),
        RandomBaseline(class_distribution=class_distribution, seed=seed),
        HeuristicBaseline(),
    ]


def evaluate_oracle(
    samples: List[Dict[str, Any]],
    f1_key_map: Dict[str, str] = None
) -> Dict[str, Any]:
    """
    Evaluate oracle routing on labeled samples.

    Args:
        samples: List of dicts with vector_f1, graph_f1, hybrid_f1 keys.
        f1_key_map: Optional mapping from method to F1 key name.

    Returns:
        Dict with oracle F1, per-method selection counts, etc.
    """
    if f1_key_map is None:
        f1_key_map = {
            METHOD_VECTOR: "vector_f1",
            METHOD_GRAPH: "graph_f1",
            METHOD_HYBRID: "hybrid_f1"
        }

    oracle = OracleBaseline()
    total_f1 = 0.0
    selection_counts = {METHOD_VECTOR: 0, METHOD_GRAPH: 0, METHOD_HYBRID: 0}

    for sample in samples:
        scores = {
            "vector_f1": sample.get(f1_key_map[METHOD_VECTOR], 0.0),
            "graph_f1": sample.get(f1_key_map[METHOD_GRAPH], 0.0),
            "hybrid_f1": sample.get(f1_key_map[METHOD_HYBRID], 0.0),
        }
        decision = oracle.route_from_scores(
            scores["vector_f1"], scores["graph_f1"], scores["hybrid_f1"]
        )
        selection_counts[decision] += 1

        best_f1 = max(scores.values())
        total_f1 += best_f1

    n = len(samples)
    return {
        "oracle_avg_f1": total_f1 / n if n > 0 else 0.0,
        "selection_counts": selection_counts,
        "selection_pcts": {k: v / n * 100 for k, v in selection_counts.items()} if n > 0 else {},
        "total_samples": n,
    }
