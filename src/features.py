"""
Feature extraction for router training.
Features: Query embeddings (d_e-dim) + Complexity (22-dim) + Syntactic (5-dim) = d_e + 27
"""
import json
import re
from typing import List, Dict, Any, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
import spacy
from tqdm import tqdm

from .config import ROUTER_EMBEDDING_MODEL, SPACY_MODEL, PROCESSED_DATA_DIR, EXPERIMENTS_DIR


class FeatureExtractor:
    """Extract features from queries for router training."""

    def __init__(self):
        """Initialize feature extractor with embedding model and SpaCy."""
        print(f"Loading embedding model: {ROUTER_EMBEDDING_MODEL}")
        self.embedding_model = SentenceTransformer(ROUTER_EMBEDDING_MODEL)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()

        print(f"Loading SpaCy model: {SPACY_MODEL}")
        try:
            self.nlp = spacy.load(SPACY_MODEL)
        except OSError as exc:
            raise RuntimeError(
                f"SpaCy model '{SPACY_MODEL}' not found. "
                f"Run: python -m spacy download {SPACY_MODEL}"
            ) from exc

        # Question type keywords
        self.question_types = {
            "what": ["what"],
            "who": ["who", "whom"],
            "when": ["when"],
            "where": ["where"],
            "why": ["why"],
            "how": ["how"],
            "which": ["which"],
            "comparison": ["same", "both", "difference", "different", "compare", "or"],
            "yes_no": ["is", "are", "was", "were", "do", "does", "did", "can", "could", "would", "will"]
        }

        # Relational keywords that signal graph-suitable queries (Papers 2, 5)
        self.relational_keywords = [
            "directed by", "born in", "member of", "part of", "located in",
            "founded by", "married to", "played for", "worked at", "written by",
            "produced by", "starring", "composed by", "invented by", "discovered by",
            "capital of", "president of", "CEO of", "leader of", "founder of",
            "child of", "parent of", "sibling of", "spouse of", "successor of",
            "predecessor of", "affiliated with", "employed by", "graduated from",
            "native of", "citizen of", "associated with", "belonged to",
        ]

        # Temporal keywords that signal temporal reasoning (Paper 1)
        self.temporal_keywords = [
            "before", "after", "during", "between", "since", "until",
            "year", "century", "decade", "era", "period", "date",
            "earlier", "later", "prior", "following", "preceding",
        ]

        # Superlative keywords that signal multi-hop aggregation
        self.superlative_keywords = [
            "most", "least", "largest", "smallest", "highest", "lowest",
            "first", "last", "oldest", "youngest", "longest", "shortest",
            "best", "worst", "greatest", "fewest",
        ]

        print(f"FeatureExtractor initialized. Embedding dim: {self.embedding_dim}")

    def extract_embedding(self, query: str) -> np.ndarray:
        """Extract query embedding using sentence transformer."""
        return self.embedding_model.encode(query, convert_to_numpy=True)

    def _dep_depth(self, token) -> int:
        """Compute depth of a token in the dependency tree."""
        depth = 0
        current = token
        while current.head != current:
            depth += 1
            current = current.head
        return depth

    def extract_complexity_features(self, query: str, doc=None) -> np.ndarray:
        """
        Extract complexity features c(q) from query.

        Complexity features (22-dim):
          1.  entity_count          (normalized)
          2.  word_count            (normalized)
          3-8. question type indicators: what, who, when, where, how, why
          9.  comparison indicator
          10. bridge indicator
          --- NEW (literature-derived) ---
          11. q_which               (Paper 3: +35.7% GraphRAG advantage)
          12. q_yesno               (yes/no question indicator)
          13. estimated_hops        (Papers 1,4,5: hop count heuristic)
          14. relational_kw_count   (Papers 2,5: relational phrase count)
          15. entity_type_person    (Paper 6: person queries favor Graph)
          16. entity_type_org
          17. entity_type_gpe       (GPE/LOC entities)
          18. entity_type_date      (Paper 1: temporal → Graph +23%)
          19. entity_type_other
          20. named_entity_ratio    (Paper 10: entity_count / np_count)
          21. temporal_indicator    (Paper 1: temporal reasoning signal)
          22. superlative_indicator (multi-hop aggregation signal)

        Returns:
            np.ndarray of shape (22,)
        """
        if doc is None:
            doc = self.nlp(query)
        words = query.split()
        first_word = words[0].lower() if words else ""
        query_lower = query.lower()

        # Counts
        entity_count = len(doc.ents)
        word_count = len(words)

        # Question type indicators (6 individual dims — original)
        q_what = 1 if first_word in self.question_types["what"] else 0
        q_who = 1 if first_word in self.question_types["who"] else 0
        q_when = 1 if first_word in self.question_types["when"] else 0
        q_where = 1 if first_word in self.question_types["where"] else 0
        q_how = 1 if first_word in self.question_types["how"] else 0
        q_why = 1 if first_word in self.question_types["why"] else 0

        # Comparison indicator
        comparison = 0
        for kw in self.question_types["comparison"]:
            if kw in query_lower:
                comparison = 1
                break

        # Bridge indicator (relative/adjectival clauses suggest multi-hop)
        bridge = 1 if any(t.dep_ in {"relcl", "acl"} for t in doc) else 0

        # --- NEW FEATURES (literature-derived) ---

        # 11. "which" question type (Paper 3: +35.7% GraphRAG advantage)
        q_which = 1 if first_word in self.question_types["which"] else 0

        # 12. Yes/no question indicator
        q_yesno = 1 if first_word in self.question_types["yes_no"] else 0

        # 13. Estimated hop count heuristic (Papers 1, 4, 5)
        clause_deps = {"ccomp", "xcomp", "advcl", "relcl", "acl"}
        clause_count = sum(1 for t in doc if t.dep_ in clause_deps)
        relational_count = sum(1 for kw in self.relational_keywords if kw in query_lower)
        if entity_count >= 3 and (relational_count > 0 or clause_count >= 2):
            estimated_hops = 3.0
        elif entity_count >= 2 or bridge or clause_count >= 1:
            estimated_hops = 2.0
        else:
            estimated_hops = 1.0

        # 14. Relational keyword count (Papers 2, 5)
        # relational_count already computed above

        # 15-19. Entity type distribution (Papers 1, 6)
        ent_person = sum(1 for e in doc.ents if e.label_ == "PERSON")
        ent_org = sum(1 for e in doc.ents if e.label_ == "ORG")
        ent_gpe = sum(1 for e in doc.ents if e.label_ in {"GPE", "LOC"})
        ent_date = sum(1 for e in doc.ents if e.label_ in {"DATE", "TIME"})
        ent_other = entity_count - ent_person - ent_org - ent_gpe - ent_date

        # 20. Named entity ratio (Paper 10)
        np_count = len(list(doc.noun_chunks))
        named_entity_ratio = entity_count / max(np_count, 1)

        # 21. Temporal indicator (Paper 1: GraphRAG +23% on temporal)
        temporal_indicator = 0
        for kw in self.temporal_keywords:
            if kw in query_lower:
                temporal_indicator = 1
                break

        # 22. Superlative indicator (multi-hop aggregation)
        superlative_indicator = 0
        for kw in self.superlative_keywords:
            if kw in query_lower:
                superlative_indicator = 1
                break

        return np.array([
            # Original 10 features (positions 0-9)
            entity_count / 5.0,
            word_count / 20.0,
            q_what, q_who, q_when, q_where, q_how, q_why,
            comparison,
            bridge,
            # New 12 features (positions 10-21)
            q_which,
            q_yesno,
            estimated_hops / 3.0,  # normalized to [0.33, 0.67, 1.0]
            relational_count / 3.0,  # normalized
            ent_person / 3.0,
            ent_org / 3.0,
            ent_gpe / 3.0,
            ent_date / 3.0,
            ent_other / 3.0,
            min(named_entity_ratio, 2.0) / 2.0,  # capped and normalized
            temporal_indicator,
            superlative_indicator,
        ], dtype=np.float32)

    def extract_syntactic_features(self, query: str, doc=None) -> np.ndarray:
        """
        Extract syntactic features s(q) from query.

        Syntactic features (5-dim):
          1. dependency_depth   (max tree depth, normalized)
          2. clause_count       (subordinate clauses, normalized)
          3. np_count           (noun phrases, normalized)
          4. verb_count         (normalized)
          5. avg_token_length   (normalized)

        Returns:
            np.ndarray of shape (5,)
        """
        if doc is None:
            doc = self.nlp(query)

        # 1. Max dependency depth
        dep_depth = max((self._dep_depth(t) for t in doc), default=0)

        # 2. Clause count (subordinate clauses)
        clause_deps = {"ccomp", "xcomp", "advcl", "relcl", "acl"}
        clause_count = sum(1 for t in doc if t.dep_ in clause_deps)

        # 3. Noun phrase count
        np_count = len(list(doc.noun_chunks))

        # 4. Verb count
        verb_count = sum(1 for t in doc if t.pos_ == "VERB")

        # 5. Average token length (non-punctuation)
        content_tokens = [t for t in doc if not t.is_punct]
        avg_token_len = (
            sum(len(t.text) for t in content_tokens) / max(len(content_tokens), 1)
        )

        return np.array([
            dep_depth / 10.0,
            clause_count / 5.0,
            np_count / 5.0,
            verb_count / 5.0,
            avg_token_len / 10.0
        ], dtype=np.float32)

    def extract_features(self, query: str) -> np.ndarray:
        """
        Extract all features for a query: x = [e(q); c(q); s(q)]

        Returns:
            Combined feature vector (embedding_dim + 22 + 5 = embedding_dim + 27)
        """
        embedding = self.extract_embedding(query)
        doc = self.nlp(query)
        complexity = self.extract_complexity_features(query, doc=doc)
        syntactic = self.extract_syntactic_features(query, doc=doc)
        return np.concatenate([embedding, complexity, syntactic])

    def extract_batch(self, queries: List[str], show_progress: bool = True) -> np.ndarray:
        """
        Extract features for multiple queries.

        Returns:
            Feature matrix of shape (n_queries, embedding_dim + 27)
        """
        # Batch encode embeddings
        print("Extracting embeddings...")
        embeddings = self.embedding_model.encode(
            queries,
            show_progress_bar=show_progress,
            batch_size=32,
            convert_to_numpy=True
        )

        # Extract complexity + syntactic features (batch SpaCy for speed)
        print("Extracting complexity & syntactic features...")
        n_queries = len(queries)
        complexity_dim = 22
        syntactic_dim = 5
        extra_dim = complexity_dim + syntactic_dim  # 27
        extra_matrix = np.zeros((n_queries, extra_dim), dtype=np.float32)

        doc_iter = self.nlp.pipe(queries, batch_size=64)
        iterator = enumerate(zip(queries, doc_iter))
        if show_progress:
            iterator = tqdm(iterator, total=n_queries, desc="Query features")

        for idx, (query, doc) in iterator:
            complexity = self.extract_complexity_features(query, doc=doc)
            syntactic = self.extract_syntactic_features(query, doc=doc)
            extra_matrix[idx, :complexity_dim] = complexity
            extra_matrix[idx, complexity_dim:] = syntactic

        # Combine: [embeddings | complexity | syntactic]
        return np.concatenate([embeddings, extra_matrix], axis=1)

    def get_feature_dim(self) -> int:
        """Get total feature dimension."""
        return self.embedding_dim + 27

    @staticmethod
    def get_feature_subsets(embedding_dim: int = 384, has_retrieval: bool = False) -> Dict[str, Tuple[int, int]]:
        """
        Get named feature subsets as (start_idx, end_idx) slices.

        Args:
            embedding_dim: Dimension of the query embedding.
            has_retrieval: Whether features include 10d retrieval probe features.

        Returns:
            Dict mapping subset name to (start, end) index tuple.
            None values indicate non-contiguous subsets handled specially.
        """
        e = embedding_dim
        c = 22  # complexity features dimension
        s = 5   # syntactic features dimension
        subsets = {
            "embedding": (0, e),
            "complexity": (e, e + c),
            "complexity_original": (e, e + 10),  # first 10 original complexity features
            "complexity_new": (e + 10, e + c),    # 12 new literature-derived features
            "syntactic": (e + c, e + c + s),
            "embedding+complexity": (0, e + c),
            "embedding+syntactic": None,  # Non-contiguous, handled specially
            "complexity+syntactic": (e, e + c + s),
            "all_query": (0, e + c + s),
        }

        if has_retrieval:
            r = 10  # retrieval features dimension
            subsets.update({
                "retrieval": (e + c + s, e + c + s + r),
                "retrieval_vector": (e + c + s, e + c + s + 5),
                "retrieval_graph": (e + c + s + 5, e + c + s + 8),
                "retrieval_comparative": (e + c + s + 8, e + c + s + r),
                "embedding+retrieval": None,  # Non-contiguous
                "complexity+syntactic+retrieval": None,  # Non-contiguous
                "all": (0, e + c + s + r),
            })
        else:
            subsets["all"] = (0, e + c + s)

        return subsets

    @staticmethod
    def extract_feature_subset(
        features: np.ndarray,
        subset_name: str,
        embedding_dim: int = 384
    ) -> np.ndarray:
        """
        Extract a named feature subset from the full feature matrix.

        Supports 411d (query-only) and 421d (augmented with retrieval)
        feature matrices, as well as legacy 399d/409d formats.

        Args:
            features: Feature matrix.
            subset_name: Subset name (see get_feature_subsets()).
            embedding_dim: Dimension of the query embedding.

        Returns:
            Feature subset matrix.
        """
        e = embedding_dim
        total_dim = features.shape[1]

        # Auto-detect feature layout from total dimension
        # Legacy: 399d = e+15 (10 complexity + 5 syntactic)
        # New:    411d = e+27 (22 complexity + 5 syntactic)
        # Legacy augmented: 409d = e+25 (10c + 5s + 10r)
        # New augmented:    421d = e+37 (22c + 5s + 10r)
        if total_dim == e + 15 or total_dim == e + 25:
            # Legacy format
            c = 10
        else:
            # New format (22d complexity)
            c = 22
        s = 5
        has_retrieval = total_dim > e + c + s

        # Query-only subsets
        if subset_name == "embedding":
            return features[:, :e]
        elif subset_name == "complexity":
            return features[:, e:e+c]
        elif subset_name == "complexity_original":
            return features[:, e:e+10]
        elif subset_name == "complexity_new":
            if c > 10:
                return features[:, e+10:e+c]
            raise ValueError("complexity_new not available in legacy feature format")
        elif subset_name == "syntactic":
            return features[:, e+c:e+c+s]
        elif subset_name == "embedding+complexity":
            return features[:, :e+c]
        elif subset_name == "embedding+syntactic":
            return np.concatenate([features[:, :e], features[:, e+c:e+c+s]], axis=1)
        elif subset_name == "complexity+syntactic":
            return features[:, e:e+c+s]
        elif subset_name == "all_query":
            return features[:, :e+c+s]

        # Retrieval subsets (only when augmented)
        elif subset_name == "retrieval" and has_retrieval:
            return features[:, e+c+s:e+c+s+10]
        elif subset_name == "retrieval_vector" and has_retrieval:
            return features[:, e+c+s:e+c+s+5]
        elif subset_name == "retrieval_graph" and has_retrieval:
            return features[:, e+c+s+5:e+c+s+8]
        elif subset_name == "retrieval_comparative" and has_retrieval:
            return features[:, e+c+s+8:e+c+s+10]
        elif subset_name == "embedding+retrieval" and has_retrieval:
            return np.concatenate([features[:, :e], features[:, e+c+s:e+c+s+10]], axis=1)
        elif subset_name == "complexity+syntactic+retrieval" and has_retrieval:
            return np.concatenate([features[:, e:e+c+s], features[:, e+c+s:e+c+s+10]], axis=1)

        # "all" returns the full matrix regardless of width
        elif subset_name == "all":
            return features

        else:
            raise ValueError(
                f"Unknown subset: {subset_name} "
                f"(has_retrieval={has_retrieval}, dim={total_dim})"
            )


def build_binary_labels_from_npy(
    labels_npy_path: str,
    output_path: str = None,
) -> np.ndarray:
    from pathlib import Path
    """
    Remap 3-class labels to binary.

    Mapping:
        0 (VECTOR) -> 0 (VECTOR_SUFFICIENT)
        1 (GRAPH)  -> 1 (GRAPH_NEEDED)
        2 (HYBRID) -> 1 (GRAPH_NEEDED)

    Args:
        labels_npy_path: Path to existing router_training_labels.npy
        output_path: Where to save binary labels. If None, derived from input path.

    Returns:
        Binary labels array.
    """
    labels = np.load(labels_npy_path)
    binary_labels = np.where(labels == 0, 0, 1).astype(np.int64)

    if output_path is None:
        p = Path(labels_npy_path)
        output_path = str(p.parent / p.name.replace("_labels", "_binary_labels"))

    np.save(output_path, binary_labels)

    unique, counts = np.unique(binary_labels, return_counts=True)
    names = ["VECTOR_SUFFICIENT", "GRAPH_NEEDED"]
    print(f"Binary labels saved to: {output_path}")
    print(f"  Shape: {binary_labels.shape}")
    for u, c in zip(unique, counts):
        print(f"  {names[u]}: {c} ({100*c/len(binary_labels):.1f}%)")

    return binary_labels


def build_training_dataset(
    labels_file: str = "training_labels.json",
    output_prefix: str = "router_training",
    exp_dir: str = None
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Build training dataset from labeled samples.

    Args:
        labels_file: JSON file with labeled samples
        output_prefix: Prefix for output files

    Returns:
        Tuple of (features, labels, query_ids)
    """
    # Load labels
    labels_path = PROCESSED_DATA_DIR / labels_file
    print(f"Loading labels from {labels_path}")

    with open(labels_path, 'r') as f:
        samples = json.load(f)

    print(f"Loaded {len(samples)} labeled samples")

    # Filter out UNSURE or invalid labels
    valid_samples = [s for s in samples if s.get("label", -1) >= 0]
    dropped = len(samples) - len(valid_samples)
    if dropped > 0:
        print(f"Dropping {dropped} samples with invalid/UNSURE labels")

    # Extract features
    extractor = FeatureExtractor()
    queries = [s["question"] for s in valid_samples]

    print("\nExtracting features...")
    features = extractor.extract_batch(queries)

    # Get labels
    labels = np.array([s["label"] for s in valid_samples], dtype=np.int64)
    query_ids = [s["id"] for s in valid_samples]

    # Save
    output_dir = PROCESSED_DATA_DIR
    if exp_dir:
        output_dir = EXPERIMENTS_DIR / exp_dir
        output_dir.mkdir(parents=True, exist_ok=True)

    features_path = output_dir / f"{output_prefix}_features.npy"
    labels_path = output_dir / f"{output_prefix}_labels.npy"
    ids_path = output_dir / f"{output_prefix}_ids.json"

    np.save(features_path, features)
    np.save(labels_path, labels)
    with open(ids_path, 'w') as f:
        json.dump(query_ids, f)

    print(f"\nSaved:")
    print(f"  Features: {features_path} - shape {features.shape}")
    print(f"  Labels: {labels_path} - shape {labels.shape}")
    print(f"  IDs: {ids_path}")

    # Print label distribution
    unique, counts = np.unique(labels, return_counts=True)
    print("\nLabel distribution:")
    label_names = ["VECTOR", "GRAPH", "HYBRID"]
    for u, c in zip(unique, counts):
        print(f"  {label_names[u]}: {c} ({100*c/len(labels):.1f}%)")

    return features, labels, query_ids


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build training dataset")
    parser.add_argument("--labels", type=str, default="training_labels.json")
    parser.add_argument("--output", type=str, default="router_training")
    parser.add_argument("--exp-dir", type=str, default=None, help="Experiment subdirectory under experiments/ (e.g. '5k')")

    args = parser.parse_args()

    features, labels, ids = build_training_dataset(
        labels_file=args.labels,
        exp_dir=args.exp_dir,
        output_prefix=args.output
    )

    print(f"\nFeature dimension: {features.shape[1]}")
