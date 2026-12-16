# Evidence-conditioned routing between vector and graph retrieval

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25288002.svg)](https://doi.org/10.5281/zenodo.25288002)

Code and data for the paper **"When is the knowledge graph needed? Evidence-conditioned routing between vector and graph retrieval for multi-hop question answering"** by Rajat Kumar Thakur and Deepika Gupta (Indian Institute of Information Technology Vadodara, International Campus Diu). The paper is under review.

## What the paper finds

For each multi-hop question, a router decides whether a cheap vector backend suffices or a graph-augmented hybrid backend is needed. On 3,722 labelled HotpotQA questions (validation split of 745):

| Router | Observes | Macro-F1 | Answer F1 | Sent to hybrid |
|---|---|---|---|---|
| MLP over 411 query features | question | 0.592 | 0.784 | 20.8% |
| GPT-6 Luna, zero-shot | question | 0.579 | 0.782 | 20.8% |
| Gemini Decision 2, zero-shot | question | 0.581 | 0.783 | 22.7% |
| GPT-6 Luna | question + vector passages | **0.720** | **0.819** | 21.7% |
| Gemini Decision 2 | question + vector passages | 0.704 | 0.813 | 14.9% |
| Always hybrid | none | 0.162 | 0.832 | 100% |

Every router that reads only the question lands near 0.59 macro-F1, whatever its capacity; reading the passages that vector retrieval already returned is what raises routing quality. The paper also reports a live latency profile, calibration, error analysis and cross-dataset results (2WikiMultiHopQA, MuSiQue).

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Vector, graph and hybrid retrieval pipelines, label generation, query features, MLP router, decision-model clients and prompts, routing metrics |
| `scripts/` | Experiment, benchmark, analysis, table and figure scripts |
| `tests/` | Offline tests (no network) |
| `experiments/` | Results behind the paper: splits and labels, metrics, decision-model responses (`5k_v2_decisions/raw/`), generated tables and figures |
| `data/` | The data needed to rebuild every number without API calls (see `data/README.md`) |

## Rebuild the paper's numbers (free, no API key)

Python 3.12 is the tested version.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.unpack_data        # decompresses the .gz files and checks their checksums
python -m pytest -q
python -m scripts.decision_analysis --reuse-e4 --out-dir out
python -m scripts.decision_tables_extra --out-dir out
```

`out/summary.json` and `out/tables/` then match the committed results in `experiments/5k_v2_decisions/`. Drop `--reuse-e4` to retrain the feature-augmented routers (five seeds, a few minutes on a CPU). `python -m scripts.paper_figures` redraws the routing-quality figure.

## Steps that call paid APIs

These are only needed to recompute the cached inputs from scratch. Keys go in a `.env` file (see `.env.example`).

| Step | Service | Code |
|---|---|---|
| Embedding passages for the vector index | OpenAI `text-embedding-ada-002` | `scripts/build_rag_indices.py` |
| Generating answers for routing labels | OpenAI (`gpt-4.1-nano`, since retired; relabelling with GPT-5.2) | `src/generate_labels.py`, `src/batch_labels.py` |
| Decision-model routers | OpenAI Decisions API (`gpt-6-luna`), Gemini Decisions API (`gemini-decision-2`) | `scripts/run_decision_suite.sh` |
| Live latency profile | OpenAI embeddings and `gpt-6-luna` generation | `scripts/latency_profile.py` |

All 34,176 decision-model requests of the study, including repeats and latency runs, cost US$3.15 at the documented price of US$0.10 per million input tokens. The costs of the embedding and label-generation runs were not logged. Because `gpt-4.1-nano` has been retired, the original labels cannot be regenerated with the same model; they are provided in `experiments/5k_v2/`.

The vector store (2.7 GB) and knowledge-graph caches (0.3 to 0.6 GB each) are not included; they are only needed to rerun retrieval and are rebuilt by `scripts/build_rag_indices.py`.

## Licence and citation

Code: MIT (`LICENSE`). Data: see `data/LICENSE-DATA.md`. The code and data are archived on Zenodo, DOI [10.5281/zenodo.25288002](https://doi.org/10.5281/zenodo.25288002) (all versions); citation metadata is in `CITATION.cff`.
