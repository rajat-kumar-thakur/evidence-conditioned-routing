"""
Batch API label generation using OpenAI Batch endpoint (50% cost savings).

Workflow:
  python -m src.batch_labels prepare  --num-samples 5000 --tag 5k_gpt52
  python -m src.batch_labels submit   --tag 5k_gpt52 --llm-model gpt-5.2-2025-12-11
  python -m src.batch_labels status   --tag 5k_gpt52
  python -m src.batch_labels process  --tag 5k_gpt52 --output labels_5k_gpt52.json
"""
import argparse
import json
import time
import datetime
import random
import gc
from pathlib import Path
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from tqdm import tqdm
from openai import OpenAI

from .config import (
    PROCESSED_DATA_DIR, OPENAI_API_KEY, VECTOR_TOP_K,
    LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, GRAPH_HOPS,
    VECTOR_EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP
)
from .data_loader import load_hotpotqa, save_samples, load_samples
from .vector_rag import VectorRAG
from .graph_rag import GraphRAG
from .utils import compute_f1, format_context, resolve_max_tokens_param, supports_temperature
from .generate_labels import (
    determine_label, LABEL_VECTOR, LABEL_GRAPH, LABEL_HYBRID,
    LABEL_UNSURE, LABEL_NAMES
)

BATCH_BASE_DIR = PROCESSED_DATA_DIR / "batch"

# Prompt templates — must match vector_rag.py and graph_rag.py exactly
VECTOR_PROMPT = """\
You are a precise question-answering system. Answer the question using ONLY the provided context.

Rules:
- Give a SHORT, DIRECT answer (1-5 words when possible)
- For yes/no questions, answer "yes" or "no"
- For names, dates, or numbers, give just the name/date/number
- If the answer is not in the context, say "unknown"

Context:
{context}

Question: {query}

Answer (be concise):"""

GRAPH_PROMPT = """\
You are a precise question-answering system. Answer the question using ONLY the provided context.
The context includes source text passages and relationships from a knowledge graph.

Rules:
- Give a SHORT, DIRECT answer (1-5 words when possible)
- For yes/no questions, answer "yes" or "no"
- For names, dates, or numbers, give just the name/date/number
- If the answer is not in the context, say "unknown"

Context:
{context}

Question: {query}

Answer (be concise):"""


def _get_batch_dir(tag: str) -> Path:
    d = BATCH_BASE_DIR / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ #
#  prepare — run retrieval, cache formatted contexts
# ------------------------------------------------------------------ #

def cmd_prepare(args):
    """Run retrieval for all samples and save contexts."""
    batch_dir = _get_batch_dir(args.tag)
    cache_path = batch_dir / "retrieval_cache.jsonl"

    num_samples = args.num_samples
    split = args.split

    # Resume check
    existing_count = 0
    if cache_path.exists() and not args.no_resume:
        with open(cache_path, "r", encoding="utf-8") as f:
            existing_count = sum(1 for _ in f)
        print(f"Retrieval cache has {existing_count} samples at {cache_path}")
        if existing_count >= num_samples:
            print("All samples already retrieved. Use --no-resume to redo.")
            return

    # Load samples (same logic as generate_labels.py)
    samples_file = f"hotpotqa_{num_samples}.json"
    samples_path = PROCESSED_DATA_DIR / samples_file

    if samples_path.exists():
        samples = load_samples(samples_file)
    else:
        print(f"Downloading {num_samples} HotpotQA samples (split={split})...")
        samples = load_hotpotqa(split=split, num_samples=num_samples)
        save_samples(samples, samples_file)

    # Deterministic shuffle (must match generate_labels.py)
    random.seed(42)
    random.shuffle(samples)
    print(f"Shuffled {len(samples)} samples (seed=42)")

    # Compact contexts for indexing
    for sample in samples:
        context = sample.get("context")
        if not context:
            continue
        compact = []
        for ctx in context:
            if not isinstance(ctx, dict):
                continue
            text = ctx.get("text")
            if text is None:
                sentences = ctx.get("sentences", [])
                text = " ".join(sentences) if isinstance(sentences, list) else str(sentences)
            compact.append({"title": ctx.get("title", ""), "text": text})
        sample["context"] = compact
    gc.collect()
    print("Compacted sample contexts")

    # Corpus iterator
    def iter_corpus():
        seen = set()
        counter = 0
        for sample in samples:
            for ctx in sample.get("context", []):
                title = ctx.get("title", "")
                if title in seen:
                    continue
                seen.add(title)
                yield {"doc_id": f"doc_{counter}", "title": title, "text": ctx.get("text", "")}
                counter += 1

    # Build indices
    collection_name = args.collection_name or f"hotpotqa_{num_samples}"

    print("\n--- Initializing Vector RAG ---")
    vector_rag = VectorRAG(collection_name=collection_name, rebuild_index=args.rebuild_index)

    if vector_rag.collection.count() == 0:
        print("Indexing documents for Vector RAG...")
        vector_rag.index_documents(iter_corpus())
    else:
        print(f"Using existing index with {vector_rag.collection.count()} chunks")

    print("\n--- Initializing GraphRAG ---")
    # Use default (nano) model for retrieval — GPT-5.2 only for answer generation in batch
    graph_rag = GraphRAG()
    triplet_cache = str(PROCESSED_DATA_DIR / "triplet_cache.json")
    graph_rag.index_documents(iter_corpus(), triplet_cache_path=triplet_cache)

    gc.collect()
    print("Index build complete")

    # Free context memory
    for sample in samples:
        sample.pop("context", None)
        sample.pop("supporting_facts", None)
    gc.collect()

    # Run retrieval
    vector_top_k = args.vector_top_k
    graph_max_docs = args.graph_max_docs
    hybrid_max_docs = args.hybrid_max_docs
    start_idx = existing_count

    if start_idx >= len(samples):
        print("All retrieval complete!")
        return

    def _retrieve_one(sample):
        question = sample["question"]
        answer = sample["answer"]

        v_docs, v_time = vector_rag.retrieve(question, vector_top_k)
        g_docs, g_time = graph_rag.retrieve(
            question, max_docs=graph_max_docs,
            allow_llm_extraction=True, allow_fallback=False
        )

        # Hybrid merge (same logic as generate_labels._process_one_sample)
        h_docs = []
        for doc in v_docs + g_docs:
            if doc not in h_docs:
                h_docs.append(doc)
            if len(h_docs) >= hybrid_max_docs:
                break

        return {
            "id": sample["id"],
            "question": question,
            "answer": answer,
            "dataset": sample.get("dataset", "hotpotqa"),
            "type": sample.get("type", ""),
            "level": sample.get("level", ""),
            "vector_context": format_context(v_docs) if v_docs else "No context found.",
            "graph_context": format_context(g_docs) if g_docs else "No context found.",
            "hybrid_context": format_context(h_docs) if h_docs else "No context found.",
            "vector_retrieval_ms": v_time,
            "graph_retrieval_ms": g_time,
            "vector_num_docs": len(v_docs),
            "graph_num_docs": len(g_docs),
            "hybrid_num_docs": len(h_docs),
            "vector_has_answer": any(answer.lower() in doc.lower() for doc in v_docs),
            "graph_has_answer": any(answer.lower() in doc.lower() for doc in g_docs),
            "hybrid_has_answer": any(answer.lower() in doc.lower() for doc in h_docs),
        }

    print(f"\n=== Retrieving samples {start_idx} to {len(samples)} ===\n")
    run_start = time.time()
    concurrent = 8
    checkpoint_every = 100

    # Open cache in append mode for streaming writes
    cache_file = open(cache_path, "a", encoding="utf-8")
    written = existing_count

    with ThreadPoolExecutor(max_workers=concurrent) as pool:
        pbar = tqdm(total=len(samples) - start_idx, desc="Retrieving")
        in_flight = {}
        next_idx = start_idx
        result_buffer = {}

        while next_idx < len(samples) and len(in_flight) < concurrent:
            fut = pool.submit(_retrieve_one, samples[next_idx])
            in_flight[fut] = next_idx
            next_idx += 1

        while in_flight:
            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for future in done:
                abs_idx = in_flight.pop(future)
                try:
                    result_buffer[abs_idx] = future.result()
                except Exception as e:
                    print(f"\n  Error on sample {abs_idx}: {e}")

                pbar.update(1)

                if next_idx < len(samples):
                    fut = pool.submit(_retrieve_one, samples[next_idx])
                    in_flight[fut] = next_idx
                    next_idx += 1

                # Flush in order
                while written in result_buffer:
                    cache_file.write(json.dumps(result_buffer.pop(written)) + "\n")
                    written += 1

                if written % checkpoint_every == 0 and written > existing_count:
                    cache_file.flush()
                    elapsed = time.time() - run_start
                    done_count = written - existing_count
                    remaining = (len(samples) - written) * elapsed / done_count
                    print(f"\n  Checkpoint: {written}/{len(samples)} | "
                          f"Elapsed: {elapsed/60:.1f}min | ETA: {remaining/60:.1f}min")

        pbar.close()

    # Flush remaining
    while written in result_buffer:
        cache_file.write(json.dumps(result_buffer.pop(written)) + "\n")
        written += 1
    cache_file.close()

    elapsed = time.time() - run_start
    print(f"\nRetrieval complete: {written} samples in {elapsed/60:.1f}min")
    print(f"Saved to {cache_path}")


# ------------------------------------------------------------------ #
#  submit — build JSONL from cache, upload, start batch
# ------------------------------------------------------------------ #

def cmd_submit(args):
    """Build batch JSONL from retrieval cache and submit to OpenAI."""
    batch_dir = _get_batch_dir(args.tag)
    cache_path = batch_dir / "retrieval_cache.jsonl"
    jsonl_path = batch_dir / "batch_requests.jsonl"
    state_path = batch_dir / "batch_state.json"

    llm_model = args.llm_model

    if not cache_path.exists():
        raise RuntimeError(f"No retrieval cache at {cache_path}. Run 'prepare' first.")

    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("batch_id"):
            print(f"Batch already submitted: {state['batch_id']}")
            print(f"Status: {state.get('status', 'unknown')}")
            print("Use 'status' to check progress or delete batch_state.json to re-submit.")
            return

    # Load cache
    cache = []
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            cache.append(json.loads(line))
    print(f"Loaded {len(cache)} retrieval results")

    # Determine correct max_tokens parameter for this model
    max_tokens_key = resolve_max_tokens_param(llm_model)

    # Build JSONL
    request_count = 0
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for i, sample in enumerate(cache):
            question = sample["question"]

            for method, ctx_key, prompt_tmpl in [
                ("vector", "vector_context", VECTOR_PROMPT),
                ("graph", "graph_context", GRAPH_PROMPT),
                ("hybrid", "hybrid_context", VECTOR_PROMPT),  # hybrid uses vector prompt
            ]:
                prompt = prompt_tmpl.format(context=sample[ctx_key], query=question)
                body = {
                    "model": llm_model,
                    "messages": [{"role": "user", "content": prompt}],
                    max_tokens_key: LLM_MAX_TOKENS,
                }
                if LLM_TEMPERATURE is not None and supports_temperature(llm_model):
                    body["temperature"] = LLM_TEMPERATURE

                req = {
                    "custom_id": f"{i}_{method}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": body,
                }
                f.write(json.dumps(req) + "\n")
                request_count += 1

    file_size_mb = jsonl_path.stat().st_size / (1024 * 1024)
    print(f"Created {request_count} requests ({file_size_mb:.1f} MB) in {jsonl_path}")

    if file_size_mb > 95:
        print("WARNING: File is close to or exceeds 100 MB limit. "
              "Consider reducing --num-samples.")

    # Upload and submit
    client = OpenAI(api_key=OPENAI_API_KEY)

    print("Uploading batch file...")
    with open(jsonl_path, "rb") as f:
        batch_file = client.files.create(file=f, purpose="batch")
    print(f"Uploaded: {batch_file.id}")

    print("Submitting batch...")
    batch = client.batches.create(
        input_file_id=batch_file.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={
            "tag": args.tag,
            "llm_model": llm_model,
            "samples": str(len(cache)),
        },
    )
    print(f"Batch created: {batch.id}")
    print(f"Status: {batch.status}")

    state = {
        "batch_id": batch.id,
        "input_file_id": batch_file.id,
        "status": batch.status,
        "llm_model": llm_model,
        "num_samples": len(cache),
        "num_requests": request_count,
        "submitted_at": datetime.datetime.now().isoformat(),
    }
    state_path.write_text(json.dumps(state, indent=2))
    print(f"\nBatch state saved to {state_path}")
    print("Run 'status' to check progress.")


# ------------------------------------------------------------------ #
#  status — poll batch progress
# ------------------------------------------------------------------ #

def cmd_status(args):
    """Check batch status."""
    batch_dir = _get_batch_dir(args.tag)
    state_path = batch_dir / "batch_state.json"

    if not state_path.exists():
        raise RuntimeError(f"No batch state found. Run 'submit' first.")

    state = json.loads(state_path.read_text())
    batch_id = state["batch_id"]

    client = OpenAI(api_key=OPENAI_API_KEY)
    batch = client.batches.retrieve(batch_id)

    state["status"] = batch.status
    state["request_counts"] = {
        "total": batch.request_counts.total,
        "completed": batch.request_counts.completed,
        "failed": batch.request_counts.failed,
    }
    if batch.output_file_id:
        state["output_file_id"] = batch.output_file_id
    if batch.error_file_id:
        state["error_file_id"] = batch.error_file_id
    state_path.write_text(json.dumps(state, indent=2))

    print(f"Batch:    {batch_id}")
    print(f"Model:    {state['llm_model']}")
    print(f"Status:   {batch.status}")
    print(f"Progress: {batch.request_counts.completed}/{batch.request_counts.total} "
          f"({batch.request_counts.failed} failed)")

    if batch.status == "completed":
        print(f"\nBatch complete! Run 'process' to create labels.")
    elif batch.status == "failed":
        print(f"\nBatch failed!")
        if batch.error_file_id:
            print(f"Error file: {batch.error_file_id}")
    elif batch.status in ("in_progress", "finalizing"):
        if batch.request_counts.completed > 0:
            pct = batch.request_counts.completed / batch.request_counts.total * 100
            print(f"\n{pct:.1f}% complete")


# ------------------------------------------------------------------ #
#  process — download results, compute F1, assign labels
# ------------------------------------------------------------------ #

def cmd_process(args):
    """Download batch results and create labels file."""
    batch_dir = _get_batch_dir(args.tag)
    state_path = batch_dir / "batch_state.json"
    results_path = batch_dir / "batch_results.jsonl"
    cache_path = batch_dir / "retrieval_cache.jsonl"
    output_file = args.output

    if not state_path.exists():
        raise RuntimeError("No batch state found. Run 'submit' first.")

    state = json.loads(state_path.read_text())
    client = OpenAI(api_key=OPENAI_API_KEY)
    batch = client.batches.retrieve(state["batch_id"])

    if batch.status != "completed":
        print(f"Batch status: {batch.status} — not ready yet.")
        return

    # Download results
    if not results_path.exists():
        print("Downloading batch results...")
        content = client.files.content(batch.output_file_id)
        results_path.write_bytes(content.content)
        print(f"Saved to {results_path}")
    else:
        print(f"Using cached results at {results_path}")

    # Load retrieval cache
    cache = []
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            cache.append(json.loads(line))

    # Parse batch responses
    answers = {}
    with open(results_path, "r", encoding="utf-8") as f:
        for line in f:
            resp = json.loads(line)
            cid = resp["custom_id"]
            if resp.get("error"):
                print(f"  Error for {cid}: {resp['error']}")
                answers[cid] = "unknown"
            else:
                body = resp["response"]["body"]
                answers[cid] = body["choices"][0]["message"]["content"].strip()

    print(f"Parsed {len(answers)} responses")

    # Build labels (same format as generate_labels.py output)
    llm_model = state["llm_model"]
    labels = []

    for i, sample in enumerate(cache):
        v_answer = answers.get(f"{i}_vector", "unknown")
        g_answer = answers.get(f"{i}_graph", "unknown")
        h_answer = answers.get(f"{i}_hybrid", "unknown")

        gt = sample["answer"]
        v_f1 = compute_f1(v_answer, gt)
        g_f1 = compute_f1(g_answer, gt)
        h_f1 = compute_f1(h_answer, gt)

        label = determine_label(v_f1, g_f1, h_f1)

        labels.append({
            "id": sample["id"],
            "question": sample["question"],
            "answer": gt,
            "dataset": sample.get("dataset", "hotpotqa"),
            "type": sample.get("type", ""),
            "level": sample.get("level", ""),
            "vector_f1": v_f1,
            "graph_f1": g_f1,
            "hybrid_f1": h_f1,
            "vector_answer": v_answer,
            "graph_answer": g_answer,
            "hybrid_answer": h_answer,
            "vector_retrieval_ms": sample.get("vector_retrieval_ms", 0),
            "graph_retrieval_ms": sample.get("graph_retrieval_ms", 0),
            "hybrid_retrieval_ms": (
                sample.get("vector_retrieval_ms", 0) +
                sample.get("graph_retrieval_ms", 0)
            ),
            "vector_num_docs": sample.get("vector_num_docs", 0),
            "graph_num_docs": sample.get("graph_num_docs", 0),
            "hybrid_num_docs": sample.get("hybrid_num_docs", 0),
            "vector_has_answer": sample.get("vector_has_answer", False),
            "graph_has_answer": sample.get("graph_has_answer", False),
            "hybrid_has_answer": sample.get("hybrid_has_answer", False),
            "label": label,
            "label_name": LABEL_NAMES.get(label, "UNSURE"),
        })

    # Save labels
    output_path = PROCESSED_DATA_DIR / output_file
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)

    # Statistics
    label_counts = {LABEL_VECTOR: 0, LABEL_GRAPH: 0, LABEL_HYBRID: 0, LABEL_UNSURE: 0}
    for r in labels:
        label_counts[r["label"]] += 1

    avg_v = sum(r["vector_f1"] for r in labels) / len(labels)
    avg_g = sum(r["graph_f1"] for r in labels) / len(labels)
    avg_h = sum(r["hybrid_f1"] for r in labels) / len(labels)

    print(f"\n{'='*50}")
    print("Batch Label Generation Complete!")
    print(f"{'='*50}")
    print(f"\nTotal samples: {len(labels)}")
    print(f"  VECTOR: {label_counts[LABEL_VECTOR]} ({100*label_counts[LABEL_VECTOR]/len(labels):.1f}%)")
    print(f"  GRAPH:  {label_counts[LABEL_GRAPH]} ({100*label_counts[LABEL_GRAPH]/len(labels):.1f}%)")
    print(f"  HYBRID: {label_counts[LABEL_HYBRID]} ({100*label_counts[LABEL_HYBRID]/len(labels):.1f}%)")
    print(f"  UNSURE: {label_counts[LABEL_UNSURE]} ({100*label_counts[LABEL_UNSURE]/len(labels):.1f}%)")
    print(f"\nAverage F1:")
    print(f"  Vector RAG: {avg_v:.3f}")
    print(f"  GraphRAG:   {avg_g:.3f}")
    print(f"  HybridRAG:  {avg_h:.3f}")

    # Per-dataset breakdown
    ds_stats = {}
    for r in labels:
        ds = r.get("dataset", "unknown")
        if ds not in ds_stats:
            ds_stats[ds] = {"count": 0, "vector_f1": 0, "graph_f1": 0, "hybrid_f1": 0}
        ds_stats[ds]["count"] += 1
        ds_stats[ds]["vector_f1"] += r["vector_f1"]
        ds_stats[ds]["graph_f1"] += r["graph_f1"]
        ds_stats[ds]["hybrid_f1"] += r["hybrid_f1"]

    if len(ds_stats) > 1:
        print(f"\nPer-dataset breakdown:")
        for ds, s in sorted(ds_stats.items()):
            n = s["count"]
            print(f"  {ds} ({n}): VecF1={s['vector_f1']/n:.3f} | "
                  f"GraphF1={s['graph_f1']/n:.3f} | HybridF1={s['hybrid_f1']/n:.3f}")

    # Metadata sidecar
    meta_path = output_path.with_suffix(".meta.json")
    metadata = {
        "generated_at": datetime.datetime.now().isoformat(),
        "method": "batch_api",
        "batch_id": state["batch_id"],
        "llm_model": llm_model,
        "llm_temperature": LLM_TEMPERATURE,
        "llm_max_tokens": LLM_MAX_TOKENS,
        "vector_embedding_model": VECTOR_EMBEDDING_MODEL,
        "vector_top_k": VECTOR_TOP_K,
        "graph_hops": GRAPH_HOPS,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "shuffle_seed": 42,
        "actual_labels_generated": len(labels),
        "label_distribution": {LABEL_NAMES[k]: v for k, v in label_counts.items()},
        "avg_f1": {
            "vector": round(avg_v, 4),
            "graph": round(avg_g, 4),
            "hybrid": round(avg_h, 4),
        },
    }
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved to: {output_path}")
    print(f"Metadata: {meta_path}")


# ------------------------------------------------------------------ #
#  CLI
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Batch API label generation (50%% cost savings)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # prepare
    p = sub.add_parser("prepare", help="Run retrieval, cache contexts")
    p.add_argument("--num-samples", type=int, default=5000)
    p.add_argument("--tag", type=str, required=True, help="Batch tag (e.g. 5k_gpt52)")
    p.add_argument("--split", type=str, default="train")
    p.add_argument("--collection-name", type=str, default=None)
    p.add_argument("--rebuild-index", action="store_true")
    p.add_argument("--vector-top-k", type=int, default=VECTOR_TOP_K)
    p.add_argument("--graph-max-docs", type=int, default=10)
    p.add_argument("--hybrid-max-docs", type=int, default=12)
    p.add_argument("--no-resume", action="store_true")

    # submit
    p = sub.add_parser("submit", help="Build JSONL, upload, start batch")
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--llm-model", type=str, required=True,
                   help="LLM model for answer generation (e.g. gpt-5.2-2025-12-11)")

    # status
    p = sub.add_parser("status", help="Check batch progress")
    p.add_argument("--tag", type=str, required=True)

    # process
    p = sub.add_parser("process", help="Download results, create labels")
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--output", type=str, required=True,
                   help="Output labels filename (e.g. labels_5k_gpt52.json)")

    args = parser.parse_args()

    if args.command == "prepare":
        cmd_prepare(args)
    elif args.command == "submit":
        cmd_submit(args)
    elif args.command == "status":
        cmd_status(args)
    elif args.command == "process":
        cmd_process(args)
