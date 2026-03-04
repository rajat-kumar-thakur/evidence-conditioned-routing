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


class CascadeConfidenceBaseline:
    """
    Cascade routing: run Vector RAG first, fall back to Graph if confidence is low.

    Strategy:
    1. Retrieve top-k from vector store.
    2. If max cosine similarity >= threshold → VECTOR (confident match).
    3. Otherwise → GRAPH (vector retrieval uncertain, try structured retrieval).
    """

    name = "Cascade-Confidence"

    def __init__(self, threshold: float = 0.5, top_k: int = 10):
        self.threshold = threshold
        self.top_k = top_k
        self._vector_rag = None

    def _ensure_vector_rag(self):
        if self._vector_rag is None:
            from .vector_rag import VectorRAG
            self._vector_rag = VectorRAG()

    def route_from_similarities(self, similarities: np.ndarray) -> str:
        """Route based on pre-computed similarity scores."""
        max_sim = float(np.max(similarities)) if len(similarities) > 0 else 0.0
        return METHOD_VECTOR if max_sim >= self.threshold else METHOD_GRAPH

    def route_batch_from_similarities(
        self, similarity_list: List[np.ndarray]
    ) -> List[str]:
        """Route a batch using pre-computed similarity scores."""
        return [self.route_from_similarities(sims) for sims in similarity_list]

    @staticmethod
    def sweep_thresholds(
        similarity_list: List[np.ndarray],
        true_labels: List[str],
        thresholds: List[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Sweep threshold values and evaluate routing accuracy.

        Args:
            similarity_list: List of similarity arrays per query.
            true_labels: Ground truth routing labels.
            thresholds: Thresholds to try (default: [0.3, 0.4, 0.5, 0.6, 0.7]).

        Returns:
            List of dicts with threshold, accuracy, distribution.
        """
        if thresholds is None:
            thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

        results = []
        for t in thresholds:
            cascade = CascadeConfidenceBaseline(threshold=t)
            preds = cascade.route_batch_from_similarities(similarity_list)
            correct = sum(1 for p, l in zip(preds, true_labels) if p == l)
            acc = correct / len(true_labels) if true_labels else 0.0

            dist = {METHOD_VECTOR: 0, METHOD_GRAPH: 0}
            for p in preds:
                dist[p] = dist.get(p, 0) + 1

            results.append({
                "threshold": t,
                "accuracy": acc,
                "distribution": dist,
                "n_samples": len(true_labels),
            })

        return results


class RetrievalQualityCascade:
    """
    Cascade routing comparing vector confidence vs graph entity coverage.

    Strategy:
    1. Compute vector similarity score (from pre-computed retrieval features).
    2. Compute graph entity coverage (from pre-computed retrieval features).
    3. Route to whichever has the stronger signal.
    4. If both strong or both weak → HYBRID.
    """

    name = "Retrieval-Quality-Cascade"

    def __init__(
        self,
        vec_threshold: float = 0.75,
        graph_threshold: float = 0.5,
    ):
        self.vec_threshold = vec_threshold
        self.graph_threshold = graph_threshold

    def route_from_retrieval_features(self, retrieval_feats: np.ndarray) -> str:
        """
        Route based on 10d retrieval features.

        Expected feature order:
          [0] vec_mean_sim, [1] vec_max_sim, [2] vec_min_sim,
          [3] vec_std_sim, [4] vec_high_conf_frac,
          [5] graph_entity_coverage, [6] graph_max_degree_norm,
          [7] graph_num_matched_norm,
          [8] comp_high_vec_conf, [9] comp_high_graph_cov
        """
        vec_max_sim = retrieval_feats[1]
        graph_coverage = retrieval_feats[5]

        vec_strong = vec_max_sim >= self.vec_threshold
        graph_strong = graph_coverage >= self.graph_threshold

        if vec_strong and not graph_strong:
            return METHOD_VECTOR
        elif graph_strong and not vec_strong:
            return METHOD_GRAPH
        else:
            # Both strong or both weak → hybrid
            return METHOD_HYBRID

    def route_batch_from_retrieval_features(
        self, retrieval_features: np.ndarray
    ) -> List[str]:
        """Route batch using retrieval feature matrix (N, 10)."""
        return [
            self.route_from_retrieval_features(retrieval_features[i])
            for i in range(len(retrieval_features))
        ]


def get_all_baselines(
    class_distribution: Dict[str, float] = None,
    seed: int = 42,
    include_cascade: bool = False,
) -> List:
    """Return instances of all non-oracle baselines."""
    baselines = [
        AlwaysVectorBaseline(),
        AlwaysGraphBaseline(),
        AlwaysHybridBaseline(),
        MajorityClassBaseline(),
        RandomBaseline(class_distribution=class_distribution, seed=seed),
        HeuristicBaseline(),
    ]
    if include_cascade:
        baselines.append(CascadeConfidenceBaseline())
        baselines.append(RetrievalQualityCascade())
    return baselines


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
