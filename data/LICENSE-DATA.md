# Data licence

The code in this repository is under the MIT licence (`LICENSE`). The data files are derived from public question-answering datasets whose text comes from Wikipedia, and are shared under the licence of their source:

| Files | Source | Licence |
|---|---|---|
| `data/processed/hotpotqa_5000.json.gz`, `labels_5k_gpt52.json`, `labels_clean_margin01.json`, `batch/5k_gpt52/*`, `batch/cross_v1/retrieval_cache_hotpotqa.jsonl` | HotpotQA (Yang et al., EMNLP 2018) | CC BY-SA 4.0 |
| `batch/cross_v1/retrieval_cache_2wikimultihopqa.jsonl` | 2WikiMultiHopQA (Ho et al., COLING 2020) | Apache License 2.0, as released by its authors |
| `batch/cross_v1/retrieval_cache_musique.jsonl` | MuSiQue (Trivedi et al., TACL 2022) | CC BY 4.0, as released by its authors |

Generated answers, routing labels, decision-model probabilities, query features and router checkpoints in `data/` and `experiments/` were produced by the authors from these datasets and are shared under CC BY-SA 4.0. Please cite the original datasets as well as this work when reusing the data.
