"""Debug script to check graph contents."""
from .data_loader import load_samples, get_corpus_from_samples
from .graph_rag import GraphRAG

# Load and build
samples = load_samples("hotpotqa_100.json")
corpus = get_corpus_from_samples(samples)

graph_rag = GraphRAG()
graph_rag.index_documents(corpus, show_progress=False)

# Check for specific entities
test_query = "Were Scott Derrickson and Ed Wood of the same nationality?"
print(f"\nQuery: {test_query}")

# What entities does SpaCy extract?
entities = graph_rag.extract_entities(test_query)
print(f"\nSpaCy extracted entities: {entities}")
entity_texts = set(e["text"] for e in entities)
print(f"Entity texts: {entity_texts}")

# Check if these entities are graph nodes
print("\n--- Checking exact matches in graph ---")
for ent in entity_texts:
    has_node = graph_rag.graph.has_node(ent)
    print(f"  '{ent}' in graph: {has_node}")

# Check entity_to_docs mapping
print("\n--- entity_to_docs mapping ---")
for ent in entity_texts:
    docs = graph_rag.entity_to_docs.get(ent, [])
    print(f"  '{ent}' -> {len(docs)} docs: {[d['title'] for d in docs[:3]]}")

# Manually trace retrieval
print("\n--- Manual retrieval trace ---")
seed_nodes = set()
for entity in entity_texts:
    if graph_rag.graph.has_node(entity):
        seed_nodes.add(entity)
print(f"Seed nodes: {seed_nodes}")

# Check what docs these seed nodes map to
print("\n--- Documents from seed nodes ---")
for node in seed_nodes:
    docs = graph_rag.entity_to_docs.get(node, [])
    for d in docs:
        print(f"  {node} -> {d['title']}")

# Now run actual retrieval
print("\n--- Actual retrieval result ---")
retrieved_docs, time_ms = graph_rag.retrieve(test_query)
print(f"Retrieved {len(retrieved_docs)} docs in {time_ms:.1f}ms")
for i, doc in enumerate(retrieved_docs[:3]):
    print(f"  [{i+1}] {doc[:100]}...")
