# AdaptiveRAG

**Learning When to Use Vector vs Graph Retrieval for Multi-Hop Question Answering**

A BTP research project comparing Vector RAG and GraphRAG, with a novel learned router that selects the optimal method per query.

---

## Documentation

**[Full Research Plan](docs/RESEARCH_PLAN.md)** - Complete methodology, timeline, and implementation details

**Literature Notes** - Paper summaries in `docs/literature/notes/`

**Research Papers** - 14 PDFs in `docs/literature/papers/`

---

## Quick Summary (Targets)

| Method | Target F1 | Target Latency |
|--------|-----------|----------------|
| Vector RAG | ~0.55 | 50ms |
| GraphRAG | ~0.62 | 500ms |
| **AdaptiveRAG** | **~0.68** | **250ms** |

*Targets from research plan; actual results depend on dataset, index quality, and labeling.*

## Quickstart (Current Pipeline)

Generate labels (multi-dataset, rebuild index):
```
python -m src.generate_labels --multi-dataset --output training_labels_v2.json --rebuild-index --no-resume
```

Build router features:
```
python -m src.features --labels training_labels_v2.json --output router_training_v2
```

Train router:
```
python -m src.router --train --model router_model_v2.pt
```

Evaluate (retrieval-only sanity check):
```
python -m src.evaluate --data multi_dataset_combined.json --method hybrid --limit 200 --skip-llm
```

---

**Author:** Rajat Kumar Thakur
**Supervisor:** Dr. Deepika Gupta
**Project:** BTP Sem VIII, 2026
