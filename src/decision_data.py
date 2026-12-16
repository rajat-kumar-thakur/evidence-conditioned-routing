"""
Data access for the decision-model router benchmark.

- ``load_split``: the exact 2,977/745 stratified split used by the published MLP router
  (``train_test_split(test_size=0.2, random_state=42, stratify=y)`` over the 3,722 usable
  HotpotQA queries; binary label 1 = GRAPH_NEEDED = 3-class label GRAPH or HYBRID).
- ``load_items``: question text plus the passages Vector RAG retrieved, per dataset.
- ``load_outcomes``: per-query answer quality of each backend (F1/EM), used for end-to-end scores.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.model_selection import train_test_split

from .config import EXPERIMENTS_DIR, PROCESSED_DATA_DIR

HOTPOT5K = "hotpot5k"
CROSS_DATASETS = ("hotpotqa", "2wikimultihopqa", "musique")
DATASETS = (HOTPOT5K,) + tuple(f"cross_{d}" for d in CROSS_DATASETS)

_SPLIT_DIR = EXPERIMENTS_DIR / "5k_v2"
_HOTPOT_CACHE = PROCESSED_DATA_DIR / "batch" / "5k_gpt52" / "retrieval_cache.jsonl"
_CROSS_DIR = PROCESSED_DATA_DIR / "batch" / "cross_v1"
_GPT52_LABELS = PROCESSED_DATA_DIR / "labels_5k_gpt52.json"


@dataclass(frozen=True)
class Split:
    ids: List[str]
    y: np.ndarray          # binary: 0 VECTOR_SUFFICIENT, 1 GRAPH_NEEDED
    y3: np.ndarray         # 3-class: 0 VECTOR, 1 GRAPH, 2 HYBRID
    train_idx: np.ndarray
    val_idx: np.ndarray


@lru_cache(maxsize=1)
def load_split(exp_dir: Path = _SPLIT_DIR) -> Split:
    ids = json.loads((exp_dir / "router_training_ids.json").read_text(encoding="utf-8"))
    y = np.load(exp_dir / "router_binary_labels.npy")
    y3 = np.load(exp_dir / "router_training_labels.npy")
    if len(ids) != len(y) or not np.array_equal(y, (y3 != 0).astype(y.dtype)):
        raise ValueError("ids/labels misaligned or binary labels != (3-class != VECTOR)")
    idx = np.arange(len(y))
    train_idx, val_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)
    return Split(list(ids), y, y3, np.sort(train_idx), np.sort(val_idx))


def _read_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_items(dataset: str) -> List[dict]:
    """Items with ``id``, ``question``, ``answer``, ``vector_context``, ``type``, ``level``.

    For ``hotpot5k`` the items are the 3,722 labelled queries in split order.
    For ``cross_<name>`` they are the 200 evaluation queries in batch order.
    """
    # *_has_answer: whether the gold answer string occurs in that backend's passages (analysis only)
    keep = ("id", "question", "answer", "vector_context", "type", "level", "dataset",
            "vector_has_answer", "graph_has_answer", "hybrid_has_answer")
    if dataset == HOTPOT5K:
        by_id = {r["id"]: r for r in _read_jsonl(_HOTPOT_CACHE)}
        split = load_split()
        missing = [i for i in split.ids if i not in by_id]
        if missing:
            raise ValueError(f"{len(missing)} labelled ids missing from retrieval cache")
        return [{k: by_id[i].get(k) for k in keep} for i in split.ids]
    if dataset.startswith("cross_"):
        name = dataset[len("cross_"):]
        rows = _read_jsonl(_CROSS_DIR / f"retrieval_cache_{name}.jsonl")
        return [{k: r.get(k) for k in keep} for r in rows]
    raise ValueError(f"unknown dataset {dataset}")


def _cross_answers() -> Dict[str, str]:
    answers: Dict[str, str] = {}
    for rec in _read_jsonl(_CROSS_DIR / "batch_results.jsonl"):
        if rec.get("error"):
            answers[rec["custom_id"]] = "unknown"
        else:
            answers[rec["custom_id"]] = rec["response"]["body"]["choices"][0]["message"]["content"].strip()
    return answers


def load_outcomes(dataset: str) -> Dict[str, Dict[str, float]]:
    """Per-query ``{vector,graph,hybrid}_{f1,em}`` for end-to-end scoring.

    ``hotpot5k`` uses the stored GPT-5.2 generations (the gpt-4.1-nano per-query file is
    unavailable and the model is retired); ``cross_*`` uses the stored gpt-4.1-nano
    generations, scored exactly as ``scripts/cross_dataset_eval.py`` does.
    """
    from .utils import compute_exact_match, compute_f1

    out: Dict[str, Dict[str, float]] = {}
    if dataset == HOTPOT5K:
        for r in json.loads(_GPT52_LABELS.read_text(encoding="utf-8")):
            gold = r["answer"]
            out[r["id"]] = {
                f"{m}_{s}": (compute_f1 if s == "f1" else compute_exact_match)(r.get(f"{m}_answer") or "", gold)
                for m in ("vector", "graph", "hybrid") for s in ("f1", "em")
            }
        return out
    name = dataset[len("cross_"):]
    answers = _cross_answers()
    # custom_id uses a global index across datasets in file order (see cross_dataset_eval.py)
    offset = 0
    for ds in sorted(p.stem.replace("retrieval_cache_", "") for p in _CROSS_DIR.glob("retrieval_cache_*.jsonl")):
        rows = _read_jsonl(_CROSS_DIR / f"retrieval_cache_{ds}.jsonl")
        if ds == name:
            for i, r in enumerate(rows):
                gold = r["answer"]
                rec = {}
                for m in ("vector", "graph", "hybrid"):
                    ans = answers.get(f"{ds}_{i + offset}_{m}", "unknown")
                    rec[f"{m}_f1"] = compute_f1(ans, gold)
                    rec[f"{m}_em"] = compute_exact_match(ans, gold)
                out[r["id"]] = rec
            return out
        offset += len(rows)
    raise ValueError(f"unknown cross dataset {name}")
