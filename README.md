# AdaptiveRAG

**Learning When to Use Vector vs Graph Retrieval for Multi-Hop Question Answering**

A BTP research project comparing Vector RAG and GraphRAG, with a novel learned router that selects the optimal method per query.

---

## Documentation

**[Full Research Plan](docs/RESEARCH_PLAN.md)** - Complete methodology, timeline, and implementation details

**Literature Notes** - Paper summaries in `docs/literature/notes/`

**Research Papers** - 14 PDFs in `docs/literature/papers/`

---

## Quick Summary

| Method | F1 Score | Latency |
|--------|----------|---------|
| Vector RAG | ~0.55 | 50ms |
| GraphRAG | ~0.62 | 500ms |
| **AdaptiveRAG** | **~0.68** | **250ms** |

---

**Author:** Rajat Kumar Thakur
**Supervisor:** Dr. Deepika Gupta
**Project:** BTP Sem VIII, 2026
