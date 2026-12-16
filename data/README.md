# Data

Everything needed to rebuild the paper's numbers without calling any API. Files larger than 5 MB are stored gzip-compressed (`.gz`); run `python -m scripts.unpack_data` once to restore them next to the compressed copies and check every file against `MANIFEST.sha256`.

## HotpotQA sample (5,000 questions)

| File | Contents | Used by |
|---|---|---|
| `processed/hotpotqa_5000.json.gz` | The 5,000 questions sampled from the HotpotQA training set (shuffle seed 42), with answers, types, levels and distractor paragraphs | label generation, retrieval |
| `processed/labels_5k_gpt52.json` (+ `.meta.json`) | Per-question answers, answer F1 and retrieval times of the vector, graph and hybrid configurations with GPT-5.2 (`gpt-5.2-2025-12-11`) as generator | end-to-end answer quality on the validation split |
| `processed/labels_clean_margin01.json` | The 464 questions kept by the clean-label filter (margin 0.1) | supplementary experiments |
| `processed/batch/5k_gpt52/retrieval_cache.jsonl.gz` | The passages each backend retrieved for every question (vector top-10, graph, hybrid) | evidence-conditioned routers, failure analysis |
| `processed/batch/5k_gpt52/batch_results.jsonl.gz` | GPT-5.2 answers generated from those passages | provenance of the labels above |

## Cross-dataset sets (200 questions each)

| File | Contents | Used by |
|---|---|---|
| `processed/batch/cross_v1/retrieval_cache_{hotpotqa,2wikimultihopqa,musique}.jsonl` | Questions, gold answers and retrieved passages from the validation splits | cross-dataset evaluation |
| `processed/batch/cross_v1/batch_results.jsonl` | `gpt-4.1-nano` answers for every backend | cross-dataset answer F1 |
| `processed/batch/cross_v1/prepare_meta.json` | Sampling and retrieval settings | provenance |

## Router inputs and checkpoints (under `experiments/`)

| File | Contents |
|---|---|
| `experiments/5k_v2/router_training_ids.json`, `router_binary_labels.npy`, `router_training_labels.npy` | Question order, binary and three-class labels; the 2,977/745 split is rebuilt from them with seed 42 |
| `experiments/5k_v2/router_training_features.npy.gz` | The 411-dimensional query features |
| `experiments/5k_v2/router_binary_smote_focal.pt` | The published MLP router |
| `experiments/5k_v2_contrastive/`, `experiments/5k_v2_augmented/` | Features and routers of the fine-tuned-encoder and retrieval-statistics variants |
| `experiments/5k_v2_decisions/raw/*.jsonl` | Every response of the two decision models (one line per question and condition) |
| `experiments/5k_v2/latency_profile_live.json` | Live, sequential stage timings on 100 validation questions |

Not included: the raw 2WikiMultiHopQA and MuSiQue releases (download them from their authors), the ChromaDB vector store and the knowledge-graph caches (rebuilt by `scripts/build_rag_indices.py`).
