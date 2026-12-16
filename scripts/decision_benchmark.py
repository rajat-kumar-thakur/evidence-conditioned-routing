"""
Run decision-model routers (OpenAI gpt-6-luna / Gemini gemini-decision-2) over a dataset.

Answers are appended to experiments/5k_v2_decisions/raw/<dataset>__<provider>__<condition>.jsonl
and already-answered queries are skipped, so the command can be re-run to resume.

Examples:
    python -m scripts.decision_benchmark --provider openai --condition query --limit 20
    python -m scripts.decision_benchmark --provider openai --condition evidence --dataset cross_musique
    python -m scripts.decision_benchmark --provider openai --condition query --split val --limit 200 --run 1
    python -m scripts.decision_benchmark --provider openai --condition query --split val --limit 300 \
        --run 100 --sequential          # latency measurement: one request at a time
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List

import numpy as np

from src.config import EXPERIMENTS_DIR  # noqa: F401  (loads .env)
from src.decision_clients import JsonlCache, make_client
from src.decision_data import DATASETS, HOTPOT5K, load_items, load_split
from src.decision_prompts import (
    CONDITIONS,
    PROMPT_VERSION,
    build_evidence_input,
    build_fewshot_input,
    build_query_input,
    question_set,
)

OUT_DIR = EXPERIMENTS_DIR / "5k_v2_decisions" / "raw"
FEWSHOT_PER_CLASS = 8
PRICE_PER_M_INPUT = 0.10  # USD per 1M input tokens, both providers (Dec 2026 docs)


def fewshot_examples(out_dir: Path) -> List[dict]:
    """16 balanced labelled examples from the TRAIN split (fixed seed), saved for the record."""
    path = out_dir / "fewshot_examples.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    split = load_split()
    items = load_items(HOTPOT5K)
    rng = np.random.RandomState(42)
    chosen = []
    for cls in (0, 1):
        pool = [i for i in split.train_idx if split.y[i] == cls]
        chosen += [int(i) for i in rng.choice(pool, FEWSHOT_PER_CLASS, replace=False)]
    rng.shuffle(chosen)
    ex = [{"id": split.ids[i], "question": items[i]["question"], "label": int(split.y[i])} for i in chosen]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ex, indent=2, ensure_ascii=False), encoding="utf-8")
    return ex


def build_input(condition: str, item: dict, examples: List[dict]) -> str:
    if condition in ("query", "diagnostics"):
        return build_query_input(item["question"])
    if condition == "evidence":
        return build_evidence_input(item["question"], item["vector_context"] or "")
    if condition == "fewshot":
        return build_fewshot_input([(e["question"], e["label"]) for e in examples], item["question"])
    raise ValueError(condition)


def select_items(dataset: str, split_name: str, limit: int | None) -> List[dict]:
    items = load_items(dataset)
    if dataset == HOTPOT5K and split_name != "all":
        split = load_split()
        idx = split.train_idx if split_name == "train" else split.val_idx
        items = [items[i] for i in idx]
    return items[:limit] if limit else items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", required=True, choices=["openai", "gemini"])
    ap.add_argument("--model", default=None, help="override model id")
    ap.add_argument("--condition", required=True, choices=CONDITIONS)
    ap.add_argument("--dataset", default=HOTPOT5K, choices=DATASETS)
    ap.add_argument("--split", default="all", choices=["all", "train", "val"], help="hotpot5k only")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--run", type=int, default=0, help="repeat index (0 = main run)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sequential", action="store_true", help="one request at a time (latency runs)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    client = make_client(args.provider, args.model)
    questions = question_set(args.condition)
    examples = fewshot_examples(args.out_dir) if args.condition == "fewshot" else []
    cache = JsonlCache(args.out_dir / f"{args.dataset}__{args.provider}__{args.condition}.jsonl")
    items = select_items(args.dataset, args.split, args.limit)

    def key(item):
        return (args.provider, client.model, PROMPT_VERSION, args.condition, item["id"], args.run)

    todo = [it for it in items if cache.get(key(it)) is None]
    print(f"{args.provider}/{client.model} {args.condition} {args.dataset}[{args.split}] run={args.run}: "
          f"{len(items)} items, {len(items) - len(todo)} cached, {len(todo)} to query")
    if not todo:
        return

    t0 = time.time()
    stats = {"done": 0, "errors": 0, "tokens": 0, "latency": []}

    def work(item):
        res = client.ask(build_input(args.condition, item, examples), questions)
        cache.put(key(item), res, query_id=item["id"], provider=args.provider, condition=args.condition,
                  dataset=args.dataset, run=args.run, prompt_version=PROMPT_VERSION,
                  sequential=bool(args.sequential))
        return res

    workers = 1 if args.sequential else max(1, args.workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, it) for it in todo]
        for fut in as_completed(futures):
            try:
                res = fut.result()
            except Exception:
                for f in futures:  # stop dispatching queued requests after a non-retryable error
                    f.cancel()
                raise
            stats["done"] += 1
            stats["tokens"] += res.input_tokens
            if res.error:
                stats["errors"] += 1
            else:
                stats["latency"].append(res.latency_ms)
            if stats["done"] % 100 == 0 or stats["done"] == len(todo):
                lat = np.median(stats["latency"]) if stats["latency"] else float("nan")
                print(f"  {stats['done']}/{len(todo)}  errors={stats['errors']}  tokens={stats['tokens']:,}  "
                      f"~${stats['tokens'] / 1e6 * PRICE_PER_M_INPUT:.3f}  median latency={lat:.0f} ms  "
                      f"elapsed={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
