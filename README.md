# GraphRAG vs Vector RAG: A Comparative Study for Multi-Hop Reasoning

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A research framework for comparing Knowledge Graph-based RAG (GraphRAG) against traditional Vector Database RAG for multi-hop reasoning tasks.

## Research Question

> **Does converting text into a Knowledge Graph improve answers for complex reasoning queries compared to standard vector similarity search?**

Example multi-hop query: *"How does the CEO's relationship with Supplier X affect the Q3 delivery delays?"*

## Project Overview

This project implements and compares two parallel RAG pipelines:

### Vector RAG Pipeline
```
Documents → Chunking → Embeddings → Vector DB → Similarity Search → LLM Answer
```

### GraphRAG Pipeline
```
Documents → Entity Extraction → Knowledge Graph → Graph Traversal → LLM Answer
```

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/graphrag-vs-vectorrag.git
cd graphrag-vs-vectorrag

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download spaCy model (for GraphRAG)
python -m spacy download en_core_web_lg
```

### 2. Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your API keys
# Required: OPENAI_API_KEY or ANTHROPIC_API_KEY
```

### 3. Add Your Data

Place your documents in `data/raw/`:
```
data/raw/
├── document1.txt
├── document2.txt
└── ...
```

### 4. Run Experiments

```bash
# Start Jupyter Lab
jupyter lab

# Open and run notebooks in order:
# 1. notebooks/01_data_exploration.ipynb
# 2. notebooks/02_vector_rag_experiments.ipynb
# 3. notebooks/03_graph_rag_experiments.ipynb
# 4. notebooks/04_comparison_analysis.ipynb
```

## Project Structure

```
graphrag-vs-vectorrag/
├── src/
│   ├── common/           # Shared utilities (config, logging, LLM clients)
│   ├── vector_rag/       # Vector RAG implementation
│   │   ├── pipeline.py   # Main pipeline
│   │   ├── vector_store.py  # FAISS/Chroma stores
│   │   └── retriever.py  # Retrieval logic
│   ├── graph_rag/        # GraphRAG implementation
│   │   ├── pipeline.py   # Main pipeline
│   │   ├── knowledge_graph.py  # Graph data structures
│   │   ├── entity_extractor.py  # NER (spaCy/LLM)
│   │   └── graph_retriever.py  # Graph traversal
│   └── evaluation/       # Benchmarking framework
│       ├── metrics.py    # F1, ROUGE, latency metrics
│       ├── benchmark.py  # Experiment runner
│       └── analyzer.py   # Result analysis
├── notebooks/            # Jupyter notebooks for experiments
├── configs/              # Experiment configurations
├── data/
│   ├── raw/              # Your input documents
│   ├── processed/        # Processed data
│   └── queries/          # Benchmark queries
├── experiments/
│   ├── results/          # Benchmark outputs
│   ├── logs/             # Experiment logs
│   └── checkpoints/      # Saved pipelines
└── docs/
    └── literature/papers/  # Reference research papers
```

## Key Features

### Vector RAG
- **Embeddings**: OpenAI `text-embedding-3-small` or Sentence Transformers (local, free)
- **Vector Stores**: FAISS (default), ChromaDB
- **Chunking**: Fixed size, sentence-based, or paragraph-based

### GraphRAG
- **Entity Extraction**: spaCy NER (free) or LLM-based (more accurate)
- **Graph Storage**: NetworkX (in-memory) or Neo4j (production)
- **Retrieval**: Entity linking + subgraph extraction + path finding

### Evaluation
- **Metrics**: F1 score, exact match, ROUGE-L, latency, cost
- **Statistical Testing**: Paired t-test with effect size
- **Analysis**: Query-by-query comparison, error analysis, visualizations

## Sample Usage

```python
from src.vector_rag import VectorRAGPipeline
from src.common.embeddings import EmbeddingModel
from src.common.llm import LLMClient

# Initialize
embedding_model = EmbeddingModel.create("openai", api_key="...")
llm_client = LLMClient.create("openai", api_key="...", model="gpt-4-turbo-preview")

# Create pipeline
pipeline = VectorRAGPipeline(
    embedding_model=embedding_model,
    llm_client=llm_client,
    chunk_size=512,
    top_k=5,
)

# Ingest documents
pipeline.ingest_from_directory("data/raw/")

# Query
response = pipeline.query("Who is the CEO of TechCorp?")
print(response.answer)
```

## Benchmark Queries

Sample multi-hop queries for evaluation (`data/queries/sample_queries.json`):

| Type | Example | Hops |
|------|---------|------|
| Single-hop | "Who is the CEO of TechCorp?" | 1 |
| Multi-hop | "How does the CEO's relationship with Supplier X affect Q3 delays?" | 3 |
| Comparison | "Compare TechCorp's growth with GlobalTech in Q3" | 2 |
| Temporal | "What events led to the stock price increase after Q2 earnings?" | 2 |

## Technology Stack

| Component | Options |
|-----------|---------|
| LLM | OpenAI GPT-4, Anthropic Claude |
| Embeddings | OpenAI, Sentence Transformers |
| Vector DB | FAISS, ChromaDB |
| Graph DB | NetworkX, Neo4j |
| NER | spaCy, LLM-based |
| Experiment Tracking | W&B, MLflow (optional) |

## Expected Results

Based on literature, we expect:
- **Vector RAG**: Better for semantic similarity, single-hop queries
- **GraphRAG**: Better for multi-hop reasoning, relationship queries
- **Trade-offs**: GraphRAG has higher extraction cost but potentially better accuracy on complex queries

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## References

Key papers in `docs/literature/papers/`:
- "RAG vs. GraphRAG: A Systematic Evaluation and Key Insights"
- "HybridRAG: Integrating Knowledge Graphs and Vector Retrieval"
- "Retrieval-Augmented Generation with Graphs (GraphRAG)"

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this work in your research, please cite:

```bibtex
@misc{graphrag-vs-vectorrag,
  author = {Your Name},
  title = {GraphRAG vs Vector RAG: A Comparative Study for Multi-Hop Reasoning},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/yourusername/graphrag-vs-vectorrag}
}
```
