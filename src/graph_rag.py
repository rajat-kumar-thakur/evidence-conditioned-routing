"""
GraphRAG Implementation using SpaCy for NER and NetworkX for knowledge graph.
"""
import time
from typing import List, Dict, Any, Set, Tuple
from collections import defaultdict
import spacy
import networkx as nx
from openai import OpenAI

from .config import (
    SPACY_MODEL, GRAPH_HOPS,
    OPENAI_API_KEY, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS,
    PROCESSED_DATA_DIR
)
from .utils import format_context


class GraphRAG:
    """Graph-based Retrieval Augmented Generation system."""

    def __init__(self):
        """Initialize GraphRAG system."""
        # Load SpaCy model for NER
        print(f"Loading SpaCy model: {SPACY_MODEL}")
        self.nlp = spacy.load(SPACY_MODEL)

        # Initialize knowledge graph
        self.graph = nx.Graph()

        # Entity to document mapping
        self.entity_to_docs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        # Document store
        self.documents: Dict[str, Dict[str, Any]] = {}

        # Initialize OpenAI client
        self.llm_client = OpenAI(api_key=OPENAI_API_KEY)

        print("GraphRAG initialized.")

    def extract_entities(self, text: str) -> List[Dict[str, str]]:
        """
        Extract named entities from text using SpaCy.

        Args:
            text: Input text

        Returns:
            List of entities with 'text' and 'label'
        """
        doc = self.nlp(text)
        entities = []

        for ent in doc.ents:
            # Filter to useful entity types
            if ent.label_ in {"PERSON", "ORG", "GPE", "LOC", "EVENT",
                             "WORK_OF_ART", "DATE", "NORP", "FAC", "PRODUCT"}:
                entities.append({
                    "text": ent.text.lower().strip(),
                    "label": ent.label_
                })

        return entities

    def _normalize_entity(self, entity: str) -> str:
        """Normalize entity text for consistent matching."""
        return entity.lower().strip()

    def index_documents(self, documents: List[Dict[str, str]], show_progress: bool = True):
        """
        Build knowledge graph from documents.

        Args:
            documents: List of dicts with 'doc_id', 'title', 'text'
            show_progress: Whether to show progress bar
        """
        from tqdm import tqdm

        iterator = tqdm(documents, desc="Building knowledge graph") if show_progress else documents

        for doc in iterator:
            doc_id = doc["doc_id"]
            title = doc["title"]
            text = doc["text"]
            full_text = f"{title}. {text}"

            # Store document
            self.documents[doc_id] = {
                "doc_id": doc_id,
                "title": title,
                "text": text
            }

            # Extract entities
            entities = self.extract_entities(full_text)
            entity_texts = list(set(e["text"] for e in entities))

            # Add title as an entity (titles are often entity names in HotpotQA)
            title_normalized = self._normalize_entity(title)
            if title_normalized not in entity_texts:
                entity_texts.append(title_normalized)

            # Add nodes and edges
            for entity in entity_texts:
                # Add node if not exists
                if not self.graph.has_node(entity):
                    self.graph.add_node(entity)

                # Map entity to document
                self.entity_to_docs[entity].append({
                    "doc_id": doc_id,
                    "title": title,
                    "text": text
                })

            # Add edges between co-occurring entities (within same document)
            for i, e1 in enumerate(entity_texts):
                for e2 in entity_texts[i+1:]:
                    if self.graph.has_edge(e1, e2):
                        # Increase weight for repeated co-occurrence
                        self.graph[e1][e2]["weight"] += 1
                    else:
                        self.graph.add_edge(e1, e2, weight=1)

        print(f"Knowledge graph built: {self.graph.number_of_nodes()} nodes, "
              f"{self.graph.number_of_edges()} edges")

    def retrieve(self, query: str, hops: int = GRAPH_HOPS, max_docs: int = 10) -> Tuple[List[str], float]:
        """
        Retrieve relevant documents using graph traversal.

        Args:
            query: The search query
            hops: Number of hops for graph traversal
            max_docs: Maximum documents to return

        Returns:
            Tuple of (list of relevant text, retrieval time in ms)
        """
        start_time = time.time()

        # Extract entities from query using NER
        query_entities = self.extract_entities(query)
        query_entity_texts = set(e["text"] for e in query_entities)

        # Also extract capitalized phrases (proper nouns) from query
        doc = self.nlp(query)
        for chunk in doc.noun_chunks:
            if chunk.text[0].isupper():
                query_entity_texts.add(chunk.text.lower())

        # Add individual capitalized words (names)
        words = query.split()
        for i, word in enumerate(words):
            clean_word = word.strip("?,.")
            if clean_word and clean_word[0].isupper() and clean_word.lower() not in {"were", "was", "is", "are", "the", "and", "or"}:
                query_entity_texts.add(clean_word.lower())
                # Check for multi-word names (e.g., "Scott Derrickson")
                if i + 1 < len(words):
                    next_word = words[i + 1].strip("?,.")
                    if next_word and next_word[0].isupper():
                        query_entity_texts.add(f"{clean_word} {next_word}".lower())

        # Find matching nodes in graph (exact match only)
        seed_nodes: Set[str] = set()

        for entity in query_entity_texts:
            if self.graph.has_node(entity):
                seed_nodes.add(entity)

        # Partial matching ONLY if no exact matches found
        if not seed_nodes:
            for entity in query_entity_texts:
                if len(entity) < 4:  # Skip short entities
                    continue
                for node in self.entity_to_docs.keys():
                    if entity in node or node in entity:
                        seed_nodes.add(node)
                        if len(seed_nodes) >= 5:
                            break
                if len(seed_nodes) >= 5:
                    break

        if not seed_nodes:
            retrieval_time = (time.time() - start_time) * 1000
            return [], retrieval_time

        # Limit seed nodes to avoid explosion
        seed_nodes = set(list(seed_nodes)[:10])

        # Multi-hop traversal using BFS with distance tracking
        node_distances: Dict[str, int] = {node: 0 for node in seed_nodes}
        current_nodes = seed_nodes.copy()
        max_visited = 500  # Cap total visited nodes

        for hop in range(1, hops + 1):
            if len(node_distances) >= max_visited:
                break

            next_nodes: Set[str] = set()
            for node in current_nodes:
                for neighbor in self.graph.neighbors(node):
                    if neighbor not in node_distances:
                        node_distances[neighbor] = hop
                        next_nodes.add(neighbor)
                        if len(node_distances) >= max_visited:
                            break
                if len(node_distances) >= max_visited:
                    break

            current_nodes = next_nodes

        # Step 1: Get documents directly linked to seed entities (highest priority)
        seed_doc_ids: List[str] = []
        for node in seed_nodes:
            for doc_info in self.entity_to_docs.get(node, []):
                if doc_info["doc_id"] not in seed_doc_ids:
                    seed_doc_ids.append(doc_info["doc_id"])

        # Step 2: Score additional documents from 1-hop and 2-hop nodes
        doc_scores: Dict[str, float] = defaultdict(float)

        for node, distance in node_distances.items():
            if distance == 0:  # Skip seed nodes, already handled
                continue
            score = 1.0 / distance  # d=1: 1, d=2: 0.5

            for doc_info in self.entity_to_docs.get(node, []):
                doc_id = doc_info["doc_id"]
                if doc_id not in seed_doc_ids:  # Don't re-score seed docs
                    doc_scores[doc_id] += score

        # Sort non-seed docs by score
        sorted_other_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)

        # Combine: seed docs first, then other docs
        final_doc_ids = seed_doc_ids[:max_docs]
        remaining_slots = max_docs - len(final_doc_ids)
        for doc_id, _ in sorted_other_docs[:remaining_slots]:
            final_doc_ids.append(doc_id)

        # Get document texts
        retrieved_texts = []
        for doc_id in final_doc_ids:
            if doc_id in self.documents:
                doc = self.documents[doc_id]
                retrieved_texts.append(f"{doc['title']}: {doc['text']}")

        retrieval_time = (time.time() - start_time) * 1000

        return retrieved_texts, retrieval_time

    def generate_answer(self, query: str, context: str) -> Tuple[str, float]:
        """
        Generate answer using LLM.

        Args:
            query: The question
            context: Retrieved context

        Returns:
            Tuple of (answer string, generation time in ms)
        """
        start_time = time.time()

        prompt = f"""Answer the question based on the given context. Be concise and direct.
If the answer cannot be found in the context, say "I don't know."

Context:
{context}

Question: {query}

Answer:"""

        response = self.llm_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS
        )

        answer = response.choices[0].message.content.strip()
        generation_time = (time.time() - start_time) * 1000

        return answer, generation_time

    def query(self, question: str, hops: int = GRAPH_HOPS) -> Dict[str, Any]:
        """
        Full GraphRAG pipeline: retrieve and generate.

        Args:
            question: The question to answer
            hops: Number of hops for traversal

        Returns:
            Dict with answer, retrieved docs, and timing info
        """
        total_start = time.time()

        # Retrieve
        documents, retrieval_time = self.retrieve(question, hops)

        # Format context
        context = format_context(documents) if documents else "No relevant context found."

        # Generate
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

    def get_graph_stats(self) -> Dict[str, Any]:
        """Get statistics about the knowledge graph."""
        return {
            "num_nodes": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
            "num_documents": len(self.documents),
            "avg_degree": sum(dict(self.graph.degree()).values()) / max(1, self.graph.number_of_nodes())
        }


def build_graph_index(samples: List[Dict[str, Any]]) -> GraphRAG:
    """
    Build knowledge graph from HotpotQA samples.

    Args:
        samples: List of HotpotQA samples

    Returns:
        Initialized GraphRAG instance with built graph
    """
    from .data_loader import get_corpus_from_samples

    # Extract corpus
    corpus = get_corpus_from_samples(samples)
    print(f"Extracted {len(corpus)} documents from {len(samples)} samples")

    # Initialize and build graph
    graph_rag = GraphRAG()
    graph_rag.index_documents(corpus)

    return graph_rag


if __name__ == "__main__":
    # Test the GraphRAG pipeline
    from .data_loader import load_samples

    # Load samples
    samples = load_samples("hotpotqa_100.json")

    # Build graph
    graph_rag = build_graph_index(samples)

    # Print stats
    print("\n" + "="*50)
    print("Graph Stats:")
    stats = graph_rag.get_graph_stats()
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # Test query
    test_question = samples[0]["question"]
    expected_answer = samples[0]["answer"]

    print("\n" + "="*50)
    print(f"Test Question: {test_question}")
    print(f"Expected Answer: {expected_answer}")

    result = graph_rag.query(test_question)

    print(f"\nGenerated Answer: {result['answer']}")
    print(f"\nRetrieved {len(result['retrieved_docs'])} documents")
    print(f"\nTiming:")
    print(f"  Retrieval: {result['timing']['retrieval_ms']:.1f}ms")
    print(f"  Generation: {result['timing']['generation_ms']:.1f}ms")
    print(f"  Total: {result['timing']['total_ms']:.1f}ms")
