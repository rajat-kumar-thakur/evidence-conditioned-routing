"""
Community-GraphRAG (Local) with source text retrieval and SpaCy-based extraction.

Key improvements over baseline:
1. Source text retrieval — returns original text chunks (not just community reports)
   Fixes the #1 failure mode: 75.5% of failures had docs but answer wasn't in them
   Based on Paper 1's KG-GraphRAG (Triplets+Text) variant
2. Fuzzy entity matching — substring and word overlap matching
   Fixes: 5% of failures from exact-match entity matching
3. SpaCy-based extraction — dependency parsing for triplets, NER for entities
   Based on Paper 11: 94% of LLM quality, ~1000x faster
4. Multi-hop graph traversal — follows edges to find relevant source chunks
5. Relevance ranking — ranks retrieved chunks by query word overlap
"""
import json
import time
import re
from typing import List, Dict, Any, Set, Tuple, Optional
from collections import defaultdict
from pathlib import Path
from openai import OpenAI
import networkx as nx

from .config import (
    GRAPH_HOPS, CHUNK_SIZE, CHUNK_OVERLAP, SPACY_MODEL,
    OPENAI_API_KEY, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS,
    GRAPH_LLM_WORKERS, GRAPH_LLM_MAX_RETRIES, GRAPH_LLM_RETRY_BACKOFF,
    GRAPH_SUMMARY_WORKERS
)
from .utils import chunk_text, format_context, apply_max_tokens_param, supports_temperature


# --- Stop words for fuzzy entity matching ---
_STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "about", "between",
    "through", "during", "before", "after", "above", "below", "and", "but",
    "or", "nor", "not", "so", "yet", "both", "either", "neither", "each",
    "every", "all", "any", "few", "more", "most", "other", "some", "such",
    "no", "only", "own", "same", "than", "too", "very", "just", "because",
    "how", "what", "which", "who", "whom", "this", "that", "these", "those",
    "i", "me", "my", "we", "our", "you", "your", "he", "him", "his", "she",
    "her", "it", "its", "they", "them", "their", "also", "many", "much",
})


# --- LLM Prompt Templates (kept for fallback) ---

TRIPLET_EXTRACTION_PROMPT = """Extract all knowledge triplets (subject, relation, object) from the following text.
Each triplet should capture a factual relationship between two entities.

Rules:
- Extract ONLY factual relationships explicitly stated in the text
- Entities should be proper nouns, named entities, or key concepts
- Relations should be concise verb phrases (e.g., "is capital of", "founded", "born in")
- Return a JSON array of objects with keys: "head", "relation", "tail"
- If no triplets can be extracted, return an empty array []

Text:
{text}

Return ONLY valid JSON array, no other text:"""

ENTITY_EXTRACTION_PROMPT = """Extract all named entities from the following query.
Return ONLY a comma-separated list of entity names, nothing else.
Include people, places, organizations, events, works of art, dates, and key concepts.

Query: {query}

Entities:"""

COMMUNITY_SUMMARY_PROMPT = """You are an analyst summarizing a community of related entities from a knowledge graph.

The community contains the following entities and their relationships:

Entities:
{entities}

Relationships:
{relationships}

Source text excerpts:
{source_texts}

Write a comprehensive summary of this community that captures:
1. The key entities and what they are
2. The main relationships between them
3. Any notable facts or patterns

Keep the summary concise but informative (3-6 sentences).

Summary:"""


class GraphRAG:
    """Community-GraphRAG (Local) with source text retrieval and SpaCy extraction."""

    def __init__(self, use_spacy: bool = True, llm_model: str = None):
        """Initialize GraphRAG.

        Args:
            use_spacy: If True, use SpaCy for triplet/entity extraction (fast).
                       If False, use LLM (slow but slightly higher quality).
            llm_model: LLM model ID for generation/extraction. Defaults to config.LLM_MODEL.
        """
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY not set.")

        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.use_spacy = use_spacy
        self.llm_model = llm_model or LLM_MODEL

        # Load SpaCy model
        if use_spacy:
            import spacy
            self.nlp = spacy.load(SPACY_MODEL)
            print(f"SpaCy model loaded: {SPACY_MODEL}")
        else:
            self.nlp = None

        # Knowledge graph (NetworkX)
        self.graph = nx.MultiDiGraph()

        # Chunk storage: chunk_id -> chunk text
        self.chunks: Dict[str, str] = {}

        # Triplet-to-chunk mapping: (head, relation, tail) -> list of chunk_ids
        self.triplet_chunks: Dict[tuple, List[str]] = defaultdict(list)

        # Entity name normalization index: normalized -> set of original forms
        self.entity_index: Dict[str, Set[str]] = defaultdict(set)

        # Community detection results
        self.communities: Dict[int, List[str]] = {}
        self.entity_to_community: Dict[str, int] = {}
        self.community_reports: Dict[str, str] = {}
        self.entity_descriptions: Dict[str, str] = {}

        print(f"GraphRAG initialized (use_spacy={use_spacy}, chunk_size={CHUNK_SIZE})")

    # ------------------------------------------------------------------ #
    # Normalization
    # ------------------------------------------------------------------ #

    def _normalize_entity(self, entity: str) -> str:
        """Normalize entity text for consistent matching."""
        return entity.lower().strip()

    # ------------------------------------------------------------------ #
    # LLM helpers (kept for fallback)
    # ------------------------------------------------------------------ #

    def _chat_completion_with_retries(self, params: Dict[str, Any]):
        """Call chat.completions with retry/backoff for transient failures."""
        attempt = 0
        while True:
            try:
                return self.client.chat.completions.create(**params)
            except Exception:
                attempt += 1
                if attempt > GRAPH_LLM_MAX_RETRIES:
                    raise
                sleep_s = GRAPH_LLM_RETRY_BACKOFF * (2 ** (attempt - 1))
                time.sleep(sleep_s)

    # ------------------------------------------------------------------ #
    # Triplet Extraction — LLM (fallback)
    # ------------------------------------------------------------------ #

    def _extract_triplets_llm(self, text: str) -> List[Dict[str, str]]:
        """Extract (head, relation, tail) triplets from text using LLM."""
        prompt = TRIPLET_EXTRACTION_PROMPT.format(text=text)

        try:
            params = {
                "model": self.llm_model,
                "messages": [{"role": "user", "content": prompt}]
            }
            params = apply_max_tokens_param(params, self.llm_model, 1024)
            if LLM_TEMPERATURE is not None and supports_temperature(self.llm_model):
                params["temperature"] = LLM_TEMPERATURE

            response = self._chat_completion_with_retries(params)
            raw = response.choices[0].message.content.strip()

            # Parse JSON — handle markdown code fences
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()

            triplets = json.loads(raw)
            if not isinstance(triplets, list):
                return []

            # Validate structure
            valid = []
            for t in triplets:
                if isinstance(t, dict) and "head" in t and "relation" in t and "tail" in t:
                    head = str(t["head"]).strip()
                    relation = str(t["relation"]).strip()
                    tail = str(t["tail"]).strip()
                    if head and relation and tail:
                        valid.append({"head": head, "relation": relation, "tail": tail})
            return valid

        except (json.JSONDecodeError, Exception):
            return []

    # ------------------------------------------------------------------ #
    # Triplet Extraction — SpaCy (fast, default)
    # ------------------------------------------------------------------ #

    def _get_noun_phrase(self, token) -> str:
        """Expand a token to its full noun phrase using spaCy noun_chunks."""
        # Try noun chunks first (most reliable)
        for chunk in token.doc.noun_chunks:
            if token.i >= chunk.start and token.i < chunk.end:
                # Remove leading determiners from the chunk text
                text = chunk.text
                if chunk[0].dep_ == "det":
                    text = chunk[1:].text if len(chunk) > 1 else chunk.text
                return text.strip()

        # Fallback: compound modifiers + token
        parts = []
        for child in sorted(token.children, key=lambda c: c.i):
            if child.dep_ in ("compound", "amod", "flat", "flat:name") and child.i < token.i:
                parts.append(child.text)
        parts.append(token.text)
        return " ".join(parts)

    def _extract_triplets_spacy(self, text: str) -> List[Dict[str, str]]:
        """Extract (head, relation, tail) triplets using SpaCy dependency parsing.

        Based on Paper 11 (Practical GraphRAG): achieves 94% of LLM quality.
        Handles: active SVO, passive voice, prepositional phrases, compound nouns.
        """
        doc = self.nlp(text)
        triplets = []

        for sent in doc.sents:
            # --- Strategy 1: SVO from dependency parse ---
            for token in sent:
                if token.pos_ not in ("VERB", "AUX"):
                    continue
                # Skip auxiliary verbs unless they're the root
                if token.pos_ == "AUX" and token.dep_ != "ROOT":
                    continue

                subjects = []
                objects = []
                is_passive = False

                for child in token.children:
                    if child.dep_ == "nsubj":
                        subjects.append(self._get_noun_phrase(child))
                    elif child.dep_ == "nsubjpass":
                        subjects.append(self._get_noun_phrase(child))
                        is_passive = True
                    elif child.dep_ in ("dobj", "attr"):
                        objects.append(self._get_noun_phrase(child))
                    elif child.dep_ == "prep":
                        for gc in child.children:
                            if gc.dep_ == "pobj":
                                obj_text = self._get_noun_phrase(gc)
                                # Store with preposition for the relation
                                objects.append(obj_text)

                # Build triplets
                rel = token.lemma_
                if is_passive:
                    # Passive: "X was founded by Y" → (Y, found, X)
                    agents = []
                    for child in token.children:
                        if child.dep_ == "agent":
                            for gc in child.children:
                                if gc.dep_ == "pobj":
                                    agents.append(self._get_noun_phrase(gc))
                    if agents:
                        for agent in agents:
                            for subj in subjects:
                                if agent and subj and len(agent) > 1 and len(subj) > 1:
                                    triplets.append({"head": agent, "relation": rel, "tail": subj})
                        continue
                    # No agent found — treat passive subject as object
                    for subj in subjects:
                        for obj in objects:
                            if subj and obj and len(subj) > 1 and len(obj) > 1:
                                triplets.append({"head": obj, "relation": rel, "tail": subj})
                    continue

                # Active voice: standard SVO
                for subj in subjects:
                    for obj in objects:
                        if subj and obj and len(subj) > 1 and len(obj) > 1:
                            triplets.append({"head": subj, "relation": rel, "tail": obj})

            # --- Strategy 2: Named entity co-occurrence fallback ---
            sent_ents = [ent for ent in doc.ents
                         if ent.start >= sent.start and ent.end <= sent.end]
            if len(sent_ents) >= 2:
                for i in range(len(sent_ents)):
                    for j in range(i + 1, len(sent_ents)):
                        e1, e2 = sent_ents[i].text, sent_ents[j].text
                        # Skip if we already have a triplet with these entities
                        already = any(
                            (t["head"].lower() == e1.lower() and t["tail"].lower() == e2.lower()) or
                            (t["head"].lower() == e2.lower() and t["tail"].lower() == e1.lower())
                            for t in triplets
                        )
                        if already:
                            continue
                        # Find verb between them
                        between = [t for t in sent
                                   if t.i > sent_ents[i].end - 1
                                   and t.i < sent_ents[j].start
                                   and t.pos_ == "VERB"]
                        rel = between[0].lemma_ if between else "related to"
                        triplets.append({"head": e1, "relation": rel, "tail": e2})

        return triplets

    # ------------------------------------------------------------------ #
    # Entity Extraction — LLM (fallback)
    # ------------------------------------------------------------------ #

    def _extract_entities_llm(self, query: str) -> List[str]:
        """Extract entities from a query using LLM."""
        prompt = ENTITY_EXTRACTION_PROMPT.format(query=query)

        try:
            params = {
                "model": self.llm_model,
                "messages": [{"role": "user", "content": prompt}]
            }
            params = apply_max_tokens_param(params, self.llm_model, 200)
            if LLM_TEMPERATURE is not None and supports_temperature(self.llm_model):
                params["temperature"] = LLM_TEMPERATURE

            response = self._chat_completion_with_retries(params)
            entities_str = response.choices[0].message.content.strip()
            entities = [e.strip() for e in entities_str.split(",") if e.strip()]
            return entities
        except Exception:
            return []

    # ------------------------------------------------------------------ #
    # Entity Extraction — SpaCy (fast, default)
    # ------------------------------------------------------------------ #

    def _extract_entities_spacy(self, query: str) -> List[str]:
        """Extract entities from a query using SpaCy NER + noun chunks.

        Eliminates 1 LLM call per query (~200ms saving).
        """
        doc = self.nlp(query)
        entities = []
        seen = set()

        # Named entities (highest priority)
        for ent in doc.ents:
            if ent.text.lower() not in seen and len(ent.text) > 1:
                entities.append(ent.text)
                seen.add(ent.text.lower())

        # Noun chunks (catch concepts NER misses)
        for chunk in doc.noun_chunks:
            # Skip pronouns, determiners-only, and very short
            if chunk.root.pos_ in ("PRON", "DET"):
                continue
            if len(chunk.text.strip()) <= 2:
                continue
            # Remove leading determiners
            text = chunk.text.strip()
            if chunk[0].dep_ == "det" and len(chunk) > 1:
                text = chunk[1:].text.strip()
            if text.lower() not in seen and len(text) > 1:
                entities.append(text)
                seen.add(text.lower())

        # Capitalized words fallback (catch proper nouns NER/chunks miss)
        for token in doc:
            if (token.text[0].isupper() and token.pos_ in ("PROPN", "NOUN")
                    and len(token.text) > 1 and token.text.lower() not in seen):
                entities.append(token.text)
                seen.add(token.text.lower())

        return entities

    # ------------------------------------------------------------------ #
    # Entity Matching — fuzzy (improved, with pre-built indexes)
    # ------------------------------------------------------------------ #

    def _build_entity_indexes(self):
        """Pre-build lookup structures for fast entity matching.

        Called once after graph construction. Avoids scanning all 362K+
        entities on every query.
        """
        from collections import defaultdict

        # word -> set of entities containing that word (inverted index)
        self._word_to_entities: Dict[str, Set[str]] = defaultdict(set)
        entity_count = 0

        for ent in self.graph.nodes():
            entity_count += 1
            words = set(ent.split()) - _STOP_WORDS
            for w in words:
                self._word_to_entities[w].add(ent)

        print(f"Entity indexes built: {entity_count} entities, "
              f"{len(self._word_to_entities)} unique words")

    def _match_entities(self, query_entities: List[str]) -> Tuple[Set[str], Dict[str, float]]:
        """Match query entities to KG entities using fuzzy matching.

        Returns:
            matched: set of matched KG entity names
            scores: dict mapping KG entity -> match quality (1.0=exact, 0.7=substr, 0.4=overlap)
        """
        # Lazy-build indexes if not yet built
        if not hasattr(self, '_word_to_entities') or self._word_to_entities is None:
            self._build_entity_indexes()

        matched = set()
        scores: Dict[str, float] = {}

        for q_ent in query_entities:
            q_norm = self._normalize_entity(q_ent)
            if not q_norm or len(q_norm) <= 1:
                continue

            # 1. Exact match on graph node table.
            if self.graph.has_node(q_norm):
                matched.add(q_norm)
                scores[q_norm] = max(scores.get(q_norm, 0), 1.0)
                continue

            # 2. Word-overlap candidates (use inverted index instead of full scan)
            q_words = set(q_norm.split()) - _STOP_WORDS
            candidates: Set[str] = set()
            for w in q_words:
                candidates |= self._word_to_entities.get(w, set())

            # 2a. Substring match — only check candidates sharing a word
            if len(q_norm) >= 3:
                for kg_ent in candidates:
                    if len(kg_ent) >= 3:
                        if q_norm in kg_ent or kg_ent in q_norm:
                            matched.add(kg_ent)
                            scores[kg_ent] = max(scores.get(kg_ent, 0), 0.7)

            # 2b. Word overlap match — only check candidates
            if q_words:
                for kg_ent in candidates:
                    kg_words = set(kg_ent.split()) - _STOP_WORDS
                    if not kg_words:
                        continue
                    overlap = q_words & kg_words
                    min_len = min(len(q_words), len(kg_words))
                    if overlap and len(overlap) >= max(1, min_len * 0.5):
                        matched.add(kg_ent)
                        quality = len(overlap) / max(len(q_words), len(kg_words))
                        scores[kg_ent] = max(scores.get(kg_ent, 0), quality * 0.4)

        # Cap to avoid noise — prefer high-quality matches
        if len(matched) > 100:
            ranked = sorted(matched, key=lambda e: scores.get(e, 0), reverse=True)
            matched = set(ranked[:100])

        return matched, scores

    # ------------------------------------------------------------------ #
    # Community Detection (unchanged — fast, no LLM)
    # ------------------------------------------------------------------ #

    def _convert_to_igraph(self):
        """Convert NetworkX MultiDiGraph to undirected igraph.Graph for Leiden."""
        import igraph as ig

        nodes = list(self.graph.nodes())
        if not nodes:
            return None, {}

        node_to_idx = {node: i for i, node in enumerate(nodes)}
        idx_to_node = {i: node for node, i in node_to_idx.items()}

        # Collect undirected edges with weights (edge count as weight)
        edge_weights = defaultdict(float)
        for u, v, _data in self.graph.edges(data=True):
            pair = tuple(sorted([node_to_idx[u], node_to_idx[v]]))
            if pair[0] != pair[1]:  # skip self-loops
                edge_weights[pair] += 1.0

        ig_graph = ig.Graph(n=len(nodes), directed=False)
        edges = list(edge_weights.keys())
        weights = [edge_weights[e] for e in edges]
        if edges:
            ig_graph.add_edges(edges)
            ig_graph.es["weight"] = weights

        return ig_graph, idx_to_node

    def _detect_communities(self) -> None:
        """Run Leiden community detection and populate community mappings."""
        import leidenalg

        if self.graph.number_of_nodes() == 0:
            return

        ig_graph, idx_to_node = self._convert_to_igraph()
        if ig_graph is None:
            return

        # Run Leiden with modularity optimization
        partition = leidenalg.find_partition(
            ig_graph,
            leidenalg.ModularityVertexPartition,
            weights="weight" if ig_graph.ecount() > 0 else None
        )

        # Build community mappings
        self.communities.clear()
        self.entity_to_community.clear()

        for community_id, members in enumerate(partition):
            entity_names = [idx_to_node[idx] for idx in members]
            self.communities[community_id] = entity_names
            for entity in entity_names:
                self.entity_to_community[entity] = community_id

        sizes = [len(m) for m in self.communities.values()]
        print(f"Detected {len(self.communities)} communities "
              f"(min={min(sizes)}, max={max(sizes)}, "
              f"avg={sum(sizes)/len(sizes):.1f})")

    def _build_entity_descriptions(self) -> None:
        """Build text descriptions for each entity from its graph edges (no LLM)."""
        self.entity_descriptions.clear()

        for node in self.graph.nodes():
            relations = []
            for _, neighbor, data in self.graph.out_edges(node, data=True):
                rel = data.get("relation", "related to")
                relations.append(f"{node} {rel} {neighbor}")
            for predecessor, _, data in self.graph.in_edges(node, data=True):
                rel = data.get("relation", "related to")
                relations.append(f"{predecessor} {rel} {node}")

            if relations:
                # Deduplicate and cap at 10
                unique = list(dict.fromkeys(relations))[:10]
                self.entity_descriptions[node] = "; ".join(unique)
            else:
                self.entity_descriptions[node] = node

    # ------------------------------------------------------------------ #
    # Community Summarization (LLM — optional)
    # ------------------------------------------------------------------ #

    def _summarize_single_community(self, comm_id: int, members: List[str]) -> Tuple[int, str]:
        """Summarize a single community using LLM with a fallback."""
        # Gather entities (cap at 20)
        entities_text = "\n".join(f"- {e}" for e in members[:20])

        # Gather relations within community (cap at 30)
        member_set = set(members)
        relations = []
        for entity in members:
            for _, neighbor, data in self.graph.out_edges(entity, data=True):
                if neighbor in member_set:
                    rel = data.get("relation", "related to")
                    relations.append(f"  {entity} --[{rel}]--> {neighbor}")
        # Deduplicate
        relations = list(dict.fromkeys(relations))[:30]
        relations_text = "\n".join(relations) or "No internal relationships found."

        # Gather source text excerpts from edges in this community
        source_texts = []
        seen_chunks = set()
        for entity in members:
            for _, _, data in self.graph.out_edges(entity, data=True):
                chunk_id = data.get("chunk_id", "")
                if chunk_id and chunk_id not in seen_chunks and chunk_id in self.chunks:
                    source_texts.append(self.chunks[chunk_id][:300])
                    seen_chunks.add(chunk_id)
                    if len(source_texts) >= 5:
                        break
            if len(source_texts) >= 5:
                break
        source_text = "\n---\n".join(source_texts) or "No source text available."

        prompt = COMMUNITY_SUMMARY_PROMPT.format(
            entities=entities_text,
            relationships=relations_text,
            source_texts=source_text
        )

        try:
            params = {
                "model": self.llm_model,
                "messages": [{"role": "user", "content": prompt}]
            }
            params = apply_max_tokens_param(params, self.llm_model, LLM_MAX_TOKENS)
            if LLM_TEMPERATURE is not None and supports_temperature(self.llm_model):
                params["temperature"] = LLM_TEMPERATURE

            response = self._chat_completion_with_retries(params)
            summary = response.choices[0].message.content.strip()
            return comm_id, summary
        except Exception:
            # Fallback: concatenate entity descriptions
            fallback = "; ".join(self.entity_descriptions.get(e, e) for e in members[:5])
            return comm_id, fallback

    def _summarize_communities(self, show_progress: bool = True) -> None:
        """Generate LLM summaries for each community."""
        from tqdm import tqdm

        self.community_reports.clear()

        communities_to_summarize = []

        for comm_id, members in self.communities.items():
            if len(members) <= 1:
                # Single entity: use description directly, no LLM needed
                entity = members[0]
                self.community_reports[comm_id] = self.entity_descriptions.get(entity, entity)
                continue
            communities_to_summarize.append(comm_id)

        summary_workers = max(1, int(GRAPH_SUMMARY_WORKERS))
        if summary_workers > 1:
            print(f"Using {summary_workers} parallel workers for community summaries")
        if summary_workers <= 1:
            for comm_id in tqdm(communities_to_summarize, desc="Summarizing communities (LLM)",
                                disable=not show_progress):
                members = self.communities[comm_id]
                comm_id, summary = self._summarize_single_community(comm_id, members)
                self.community_reports[comm_id] = summary
        else:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            with ThreadPoolExecutor(max_workers=summary_workers) as executor:
                futures = {
                    executor.submit(self._summarize_single_community, comm_id, self.communities[comm_id]): comm_id
                    for comm_id in communities_to_summarize
                }
                iterator = as_completed(futures)
                if show_progress:
                    iterator = tqdm(
                        iterator,
                        total=len(communities_to_summarize),
                        desc="Summarizing communities (LLM)"
                    )
                for future in iterator:
                    try:
                        comm_id, summary = future.result()
                    except Exception:
                        continue
                    self.community_reports[comm_id] = summary

        print(f"Generated {len(self.community_reports)} community reports "
              f"({len(communities_to_summarize)} via LLM, "
              f"{len(self.community_reports) - len(communities_to_summarize)} from descriptions)")

    def _build_community_reports_from_descriptions(self) -> None:
        """Build community reports from entity descriptions (no LLM)."""
        self.community_reports.clear()
        for comm_id, members in self.communities.items():
            descs = [self.entity_descriptions.get(e, e) for e in members[:8]]
            self.community_reports[comm_id] = "; ".join(descs)

    # ------------------------------------------------------------------ #
    # Index Documents
    # ------------------------------------------------------------------ #

    def index_documents(self, documents: List[Dict[str, str]], show_progress: bool = True,
                        triplet_cache_path: str = None):
        """Build knowledge graph and community structure from documents.

        When use_spacy=True (default):
        - Uses SpaCy dependency parsing for triplet extraction (no LLM calls)
        - Skips community summarization (uses entity descriptions instead)
        - Total time: ~1-2 minutes for 5k samples (vs ~9 hours with LLM)

        When use_spacy=False:
        - Uses LLM for triplet extraction (with caching)
        - Runs LLM community summarization
        - Total time: ~9 hours for 5k samples
        """
        from tqdm import tqdm

        # Reset all state
        self.graph.clear()
        self.chunks.clear()
        self.triplet_chunks.clear()
        self.entity_index.clear()
        self.communities.clear()
        self.entity_to_community.clear()
        self.community_reports.clear()
        self.entity_descriptions.clear()

        # Step 1 + 2: Chunk documents and extract triplets
        total_triplets = 0
        failed_chunks = 0
        total_chunks = 0
        total_docs = 0

        if self.use_spacy:
            # ---- SpaCy extraction (fast, no LLM) with bounded in-memory buffers ----
            print("Extracting triplets with SpaCy dependency parsing...")
            text_buffer: List[str] = []
            chunk_id_buffer: List[str] = []
            spacy_buffer_size = 256

            triplet_progress = None
            if show_progress:
                triplet_progress = tqdm(desc="Extracting triplets (SpaCy)", unit="chunk")

            def process_spacy_buffer():
                nonlocal total_triplets, failed_chunks
                if not text_buffer:
                    return

                batch_texts = list(text_buffer)
                batch_chunk_ids = list(chunk_id_buffer)
                text_buffer.clear()
                chunk_id_buffer.clear()

                for doc_nlp, cid in zip(
                    self.nlp.pipe(batch_texts, batch_size=200, n_process=1),
                    batch_chunk_ids
                ):
                    triplets = []
                    for sent in doc_nlp.sents:
                        # SVO extraction
                        for token in sent:
                            if token.pos_ not in ("VERB", "AUX") or (token.pos_ == "AUX" and token.dep_ != "ROOT"):
                                continue
                            subjects = []
                            objects = []
                            is_passive = False
                            for child in token.children:
                                if child.dep_ == "nsubj":
                                    subjects.append(self._get_noun_phrase(child))
                                elif child.dep_ == "nsubjpass":
                                    subjects.append(self._get_noun_phrase(child))
                                    is_passive = True
                                elif child.dep_ in ("dobj", "attr"):
                                    objects.append(self._get_noun_phrase(child))
                                elif child.dep_ == "prep":
                                    for gc in child.children:
                                        if gc.dep_ == "pobj":
                                            objects.append(self._get_noun_phrase(gc))
                            rel = token.lemma_
                            if is_passive:
                                for child in token.children:
                                    if child.dep_ == "agent":
                                        for gc in child.children:
                                            if gc.dep_ == "pobj":
                                                agent = self._get_noun_phrase(gc)
                                                for s in subjects:
                                                    if agent and s and len(agent) > 1 and len(s) > 1:
                                                        triplets.append({"head": agent, "relation": rel, "tail": s})
                            else:
                                for s in subjects:
                                    for o in objects:
                                        if s and o and len(s) > 1 and len(o) > 1:
                                            triplets.append({"head": s, "relation": rel, "tail": o})

                        # Entity co-occurrence fallback
                        sent_ents = [e for e in doc_nlp.ents if e.start >= sent.start and e.end <= sent.end]
                        if len(sent_ents) >= 2:
                            existing_pairs = {(t["head"].lower(), t["tail"].lower()) for t in triplets}
                            for i in range(len(sent_ents)):
                                for j in range(i + 1, len(sent_ents)):
                                    e1, e2 = sent_ents[i].text, sent_ents[j].text
                                    if (e1.lower(), e2.lower()) in existing_pairs or (e2.lower(), e1.lower()) in existing_pairs:
                                        continue
                                    between = [t for t in sent if t.i > sent_ents[i].end - 1 and t.i < sent_ents[j].start and t.pos_ == "VERB"]
                                    r = between[0].lemma_ if between else "related to"
                                    triplets.append({"head": e1, "relation": r, "tail": e2})

                    if not triplets:
                        failed_chunks += 1
                        continue

                    for t in triplets:
                        head = self._normalize_entity(t["head"])
                        relation = t["relation"].lower().strip()
                        tail = self._normalize_entity(t["tail"])
                        if not self.graph.has_node(head):
                            self.graph.add_node(head)
                        if not self.graph.has_node(tail):
                            self.graph.add_node(tail)
                        self.graph.add_edge(head, tail, relation=relation, chunk_id=cid)
                        self.triplet_chunks[(head, relation, tail)].append(cid)
                        self.entity_index[head].add(t["head"])
                        self.entity_index[tail].add(t["tail"])
                        total_triplets += 1

                if triplet_progress is not None:
                    triplet_progress.update(len(batch_texts))

            for doc in tqdm(documents, desc="Chunking documents", disable=not show_progress):
                total_docs += 1
                chunks = chunk_text(doc["text"], CHUNK_SIZE, CHUNK_OVERLAP)
                for i, chunk_text_content in enumerate(chunks):
                    chunk_id = f"{doc['doc_id']}_chunk_{i}"
                    self.chunks[chunk_id] = chunk_text_content
                    total_chunks += 1
                    text_buffer.append(chunk_text_content)
                    chunk_id_buffer.append(chunk_id)
                    if len(text_buffer) >= spacy_buffer_size:
                        process_spacy_buffer()

            process_spacy_buffer()
            if triplet_progress is not None:
                triplet_progress.close()

            print(f"Created {total_chunks} chunks from {total_docs} documents")

        else:
            # Step 1: Chunk all documents (LLM path still keeps explicit chunk records)
            all_chunk_data = []
            for doc in tqdm(documents, desc="Chunking documents", disable=not show_progress):
                total_docs += 1
                chunks = chunk_text(doc["text"], CHUNK_SIZE, CHUNK_OVERLAP)
                for i, chunk_text_content in enumerate(chunks):
                    chunk_id = f"{doc['doc_id']}_chunk_{i}"
                    self.chunks[chunk_id] = chunk_text_content
                    total_chunks += 1
                    all_chunk_data.append({
                        "chunk_id": chunk_id,
                        "text": chunk_text_content,
                        "doc_id": doc["doc_id"],
                        "title": doc["title"]
                    })

            print(f"Created {total_chunks} chunks from {total_docs} documents")

            # ---- LLM extraction (slow, with caching) ----
            triplet_cache = {}
            _cache_path = Path(triplet_cache_path) if triplet_cache_path else None
            if _cache_path and _cache_path.exists():
                with open(_cache_path, 'r') as f:
                    triplet_cache = json.load(f)
                print(f"Loaded triplet cache: {len(triplet_cache)} chunks cached")

            # Apply cached triplets
            if triplet_cache:
                uncached = []
                for cd in all_chunk_data:
                    cid = cd["chunk_id"]
                    if cid in triplet_cache:
                        for t in triplet_cache[cid]:
                            head = self._normalize_entity(t["head"])
                            relation = t["relation"].lower().strip()
                            tail = self._normalize_entity(t["tail"])
                            if not self.graph.has_node(head):
                                self.graph.add_node(head)
                            if not self.graph.has_node(tail):
                                self.graph.add_node(tail)
                            self.graph.add_edge(head, tail, relation=relation, chunk_id=cid)
                            self.triplet_chunks[(head, relation, tail)].append(cid)
                            self.entity_index[head].add(t["head"])
                            self.entity_index[tail].add(t["tail"])
                            total_triplets += 1
                    else:
                        uncached.append(cd)
                print(f"Cache: {len(all_chunk_data) - len(uncached)} hits, "
                      f"{len(uncached)} chunks to extract via LLM")
                all_chunk_data = uncached

            llm_workers = max(1, int(GRAPH_LLM_WORKERS))
            if llm_workers > 1:
                print(f"Using {llm_workers} parallel workers for triplet extraction")
            if llm_workers <= 1:
                for chunk_data in tqdm(all_chunk_data, desc="Extracting triplets (LLM)", disable=not show_progress):
                    chunk_id = chunk_data["chunk_id"]
                    text = chunk_data["text"]
                    triplets = self._extract_triplets_llm(text)
                    if _cache_path is not None:
                        triplet_cache[chunk_id] = triplets
                    if not triplets:
                        failed_chunks += 1
                        continue
                    for t in triplets:
                        head = self._normalize_entity(t["head"])
                        relation = t["relation"].lower().strip()
                        tail = self._normalize_entity(t["tail"])
                        if not self.graph.has_node(head):
                            self.graph.add_node(head)
                        if not self.graph.has_node(tail):
                            self.graph.add_node(tail)
                        self.graph.add_edge(head, tail, relation=relation, chunk_id=chunk_id)
                        self.triplet_chunks[(head, relation, tail)].append(chunk_id)
                        self.entity_index[head].add(t["head"])
                        self.entity_index[tail].add(t["tail"])
                        total_triplets += 1
            else:
                from concurrent.futures import ThreadPoolExecutor, as_completed

                def _extract_for_chunk(cd: Dict[str, str]) -> Tuple[str, List[Dict[str, str]]]:
                    return cd["chunk_id"], self._extract_triplets_llm(cd["text"])

                with ThreadPoolExecutor(max_workers=llm_workers) as executor:
                    futures = [executor.submit(_extract_for_chunk, cd) for cd in all_chunk_data]
                    iterator = as_completed(futures)
                    if show_progress:
                        iterator = tqdm(
                            iterator,
                            total=len(all_chunk_data),
                            desc="Extracting triplets (LLM)"
                        )
                    for future in iterator:
                        try:
                            chunk_id, triplets = future.result()
                        except Exception:
                            failed_chunks += 1
                            continue
                        if _cache_path is not None:
                            triplet_cache[chunk_id] = triplets
                        if not triplets:
                            failed_chunks += 1
                            continue
                        for t in triplets:
                            head = self._normalize_entity(t["head"])
                            relation = t["relation"].lower().strip()
                            tail = self._normalize_entity(t["tail"])
                            if not self.graph.has_node(head):
                                self.graph.add_node(head)
                            if not self.graph.has_node(tail):
                                self.graph.add_node(tail)
                            self.graph.add_edge(head, tail, relation=relation, chunk_id=chunk_id)
                            self.triplet_chunks[(head, relation, tail)].append(chunk_id)
                            self.entity_index[head].add(t["head"])
                            self.entity_index[tail].add(t["tail"])
                            total_triplets += 1

            # Save updated triplet cache
            if _cache_path is not None:
                _cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(_cache_path, 'w') as f:
                    json.dump(triplet_cache, f)
                print(f"Saved triplet cache: {len(triplet_cache)} total chunks cached")

        print(f"Knowledge graph built: {self.graph.number_of_nodes()} entities, "
              f"{total_triplets} triplets, {self.graph.number_of_edges()} edges")
        if failed_chunks > 0:
            print(f"  ({failed_chunks}/{total_chunks} chunks yielded no triplets)")

        # Step 3: Build entity descriptions (no LLM, fast)
        print("Building entity descriptions...")
        self._build_entity_descriptions()

        # Step 4: Community detection (Leiden algorithm, fast)
        print("Running community detection (Leiden)...")
        self._detect_communities()

        # Step 5: Community summarization
        if self.use_spacy:
            # No LLM summarization — use entity descriptions (fast)
            print("Building community reports from descriptions (no LLM)...")
            self._build_community_reports_from_descriptions()
        else:
            print("Generating community summaries (LLM)...")
            self._summarize_communities(show_progress=show_progress)

        # Step 6: Build entity matching indexes (for fast retrieval)
        print("Building entity matching indexes...")
        self._build_entity_indexes()

    # ------------------------------------------------------------------ #
    # Source Text Retrieval (NEW — fixes the #1 failure mode)
    # ------------------------------------------------------------------ #

    def _get_source_chunks(self, entities: Set[str], hops: int = 2) -> Dict[str, int]:
        """Get source text chunk IDs reachable from entities via graph traversal.

        Returns:
            Dict mapping chunk_id -> min hop distance (0 = directly on matched entity edge)
        """
        chunk_hops: Dict[str, int] = {}
        visited = set(entities)
        frontier = set(entities)

        for hop in range(hops):
            next_frontier = set()
            for entity in frontier:
                if self.graph.has_node(entity):
                    # Outgoing edges
                    for _, neighbor, data in self.graph.out_edges(entity, data=True):
                        chunk_id = data.get("chunk_id", "")
                        if chunk_id:
                            if chunk_id not in chunk_hops:
                                chunk_hops[chunk_id] = hop
                        if neighbor not in visited:
                            next_frontier.add(neighbor)

                    # Incoming edges
                    for predecessor, _, data in self.graph.in_edges(entity, data=True):
                        chunk_id = data.get("chunk_id", "")
                        if chunk_id:
                            if chunk_id not in chunk_hops:
                                chunk_hops[chunk_id] = hop
                        if predecessor not in visited:
                            next_frontier.add(predecessor)

            visited |= next_frontier
            frontier = next_frontier

        return chunk_hops

    def _score_relevance(self, text: str, query: str,
                         query_entities: List[str] = None) -> float:
        """Score relevance of text to query using word overlap + entity mentions.

        Combines:
        - Word overlap with query (0-1)
        - Entity name presence bonus (0-1)
        """
        text_lower = text.lower()

        # Word overlap with query
        q_words = set(query.lower().split()) - _STOP_WORDS
        t_words = set(text_lower.split())
        word_score = len(q_words & t_words) / len(q_words) if q_words else 0.0

        # Entity mention bonus: how many query entities appear in the chunk?
        entity_score = 0.0
        if query_entities:
            mentioned = sum(1 for e in query_entities if e.lower() in text_lower)
            entity_score = mentioned / len(query_entities) if query_entities else 0.0

        return word_score * 0.4 + entity_score * 0.6

    # ------------------------------------------------------------------ #
    # Retrieve (improved — returns source text + relations)
    # ------------------------------------------------------------------ #

    def retrieve(
        self,
        query: str,
        hops: int = GRAPH_HOPS,
        max_docs: int = 10,
        include_text: bool = True,
        allow_llm_extraction: bool = True,
        allow_fallback: bool = False
    ) -> Tuple[List[str], float]:
        """
        Retrieve relevant context using graph-guided source text retrieval.

        Improved pipeline:
        1. Extract entities from query (SpaCy or LLM)
        2. Fuzzy match to KG entities
        3. Multi-hop graph traversal to find source text chunks
        4. Rank chunks by query relevance
        5. Return top-k source chunks + relations
        """
        start_time = time.time()

        # Step 1: Extract query entities
        if self.use_spacy and self.nlp is not None:
            query_entities = self._extract_entities_spacy(query)
        elif allow_llm_extraction:
            query_entities = self._extract_entities_llm(query)
        else:
            query_entities = []

        # Capitalized-word fallback (always, catches proper nouns NER might miss)
        if allow_fallback or not query_entities:
            for word in query.split():
                clean = word.strip("?,.'\"!;:()")
                if clean and clean[0].isupper() and len(clean) > 1:
                    if clean.lower() not in {e.lower() for e in query_entities}:
                        query_entities.append(clean)

        if not query_entities:
            retrieval_time = (time.time() - start_time) * 1000
            return [], retrieval_time

        # Step 2: Fuzzy match to KG entities
        matched_entities, entity_scores = self._match_entities(query_entities)

        if not matched_entities:
            retrieval_time = (time.time() - start_time) * 1000
            return [], retrieval_time

        # Step 3: Multi-hop graph traversal to get source text chunks
        chunk_hops = self._get_source_chunks(matched_entities, hops=hops)

        # Step 4: Build ranked context
        context_parts = []

        # 4a: Source text chunks (PRIMARY — this is the key fix)
        if chunk_hops:
            scored_chunks = []
            for cid, hop_dist in chunk_hops.items():
                if cid in self.chunks:
                    text = self.chunks[cid]
                    # Combined score: relevance + hop proximity
                    rel_score = self._score_relevance(text, query, query_entities)
                    hop_bonus = 1.0 / (1.0 + hop_dist)  # 1.0 for hop-0, 0.5 for hop-1
                    score = rel_score * 0.7 + hop_bonus * 0.3
                    scored_chunks.append((text, score))

            # Sort by combined score (descending)
            scored_chunks.sort(key=lambda x: x[1], reverse=True)

            # Take top chunks (leave room for relations)
            for text, score in scored_chunks[:max(1, max_docs - 1)]:
                context_parts.append(text)

        # 4b: Relations as supplementary context
        relations = []
        for entity in matched_entities:
            if self.graph.has_node(entity):
                for _, neighbor, data in self.graph.out_edges(entity, data=True):
                    rel = data.get("relation", "related to")
                    relations.append(f"({entity}, {rel}, {neighbor})")
                for predecessor, _, data in self.graph.in_edges(entity, data=True):
                    rel = data.get("relation", "related to")
                    relations.append(f"({predecessor}, {rel}, {entity})")
        if relations:
            unique_relations = list(dict.fromkeys(relations))[:30]
            context_parts.append("Relations:\n" + "\n".join(unique_relations))

        # Cap total context
        context_parts = context_parts[:max_docs]

        retrieval_time = (time.time() - start_time) * 1000
        return context_parts, retrieval_time

    # ------------------------------------------------------------------ #
    # Generation (unchanged)
    # ------------------------------------------------------------------ #

    def generate_answer(self, query: str, context: str) -> Tuple[str, float]:
        """Generate answer using LLM."""
        start_time = time.time()

        prompt = f"""You are a precise question-answering system. Answer the question using ONLY the provided context.
The context includes source text passages and relationships from a knowledge graph.

Rules:
- Give a SHORT, DIRECT answer (1-5 words when possible)
- For yes/no questions, answer "yes" or "no"
- For names, dates, or numbers, give just the name/date/number
- If the answer is not in the context, say "unknown"

Context:
{context}

Question: {query}

Answer (be concise):"""

        params = {
            "model": self.llm_model,
            "messages": [{"role": "user", "content": prompt}]
        }
        params = apply_max_tokens_param(params, self.llm_model, LLM_MAX_TOKENS)
        if LLM_TEMPERATURE is not None and supports_temperature(self.llm_model):
            params["temperature"] = LLM_TEMPERATURE

        response = self.client.chat.completions.create(**params)

        answer = response.choices[0].message.content.strip()
        generation_time = (time.time() - start_time) * 1000

        return answer, generation_time

    def query(
        self,
        question: str,
        hops: int = GRAPH_HOPS,
        max_docs: int = 10,
        include_text: bool = True
    ) -> Dict[str, Any]:
        """Full GraphRAG pipeline: extract entities -> traverse graph -> generate."""
        total_start = time.time()

        documents, retrieval_time = self.retrieve(
            question,
            hops=hops,
            max_docs=max_docs,
            include_text=include_text
        )
        context = format_context(documents) if documents else "No relevant context found."
        answer, generation_time = self.generate_answer(question, context)

        total_time = (time.time() - total_start) * 1000

        return {
            "question": question,
            "answer": answer,
            "retrieved_docs": documents,
            "context": context,
            "timing": {
                "retrieval_ms": retrieval_time,
                "generation_ms": generation_time,
                "total_ms": total_time
            }
        }

    # ------------------------------------------------------------------ #
    # Stats & Cleanup
    # ------------------------------------------------------------------ #

    def get_graph_stats(self) -> Dict[str, Any]:
        """Get statistics about the knowledge graph and communities."""
        return {
            "num_entities": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
            "num_chunks": len(self.chunks),
            "num_unique_triplets": len(self.triplet_chunks),
            "num_communities": len(self.communities),
            "num_community_reports": len(self.community_reports),
            "use_spacy": self.use_spacy,
            "backend": "networkx+leiden"
        }

    def close(self):
        """Cleanup (no-op for NetworkX, kept for API compatibility)."""
        pass


def build_graph_index(samples: List[Dict[str, Any]], use_spacy: bool = True,
                      triplet_cache_path: str = None) -> GraphRAG:
    """Build knowledge graph from samples."""
    from .data_loader import get_corpus_from_samples

    corpus = get_corpus_from_samples(samples)
    print(f"Extracted {len(corpus)} documents from {len(samples)} samples")

    graph_rag = GraphRAG(use_spacy=use_spacy)
    graph_rag.index_documents(corpus, triplet_cache_path=triplet_cache_path)

    return graph_rag


if __name__ == "__main__":
    from .data_loader import load_samples

    samples = load_samples("hotpotqa_100.json")
    graph_rag = build_graph_index(samples)

    print("\n" + "="*50)
    print("Graph Stats:")
    stats = graph_rag.get_graph_stats()
    for k, v in stats.items():
        print(f"  {k}: {v}")

    test_question = samples[0]["question"]
    expected_answer = samples[0]["answer"]

    print(f"\nTest Question: {test_question}")
    print(f"Expected Answer: {expected_answer}")

    result = graph_rag.query(test_question)

    print(f"\nGenerated Answer: {result['answer']}")
    print(f"Retrieved {len(result['retrieved_docs'])} context parts")
    print(f"Retrieval: {result['timing']['retrieval_ms']:.1f}ms")
    print(f"Generation: {result['timing']['generation_ms']:.1f}ms")
    print(f"Total: {result['timing']['total_ms']:.1f}ms")

    graph_rag.close()
