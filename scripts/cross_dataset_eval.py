#!/usr/bin/env python
"""
Cross-dataset evaluation for journal-quality generalizability analysis.

Uses OpenAI Batch API (50% cost savings) with gpt-4.1-nano for answer generation.

Evaluates the AdaptiveRAG router (trained on HotpotQA) on:
  1. HotpotQA dev (in-distribution)
  2. 2WikiMultiHopQA dev (out-of-distribution)
  3. MuSiQue dev (out-of-distribution)

Workflow (same pattern as batch_labels.py):
  python -m scripts.cross_dataset_eval prepare  --tag cross_v1 --samples 200
  python -m scripts.cross_dataset_eval submit   --tag cross_v1
  python -m scripts.cross_dataset_eval status   --tag cross_v1
  python -m scripts.cross_dataset_eval process  --tag cross_v1 --exp-dir 5k_v2

For retrieval-only mode (no LLM, no API cost):
  python -m scripts.cross_dataset_eval offline --exp-dir 5k_v2 --samples 200 --skip-llm
"""
import argparse
import json
import sys
import os
import time
import datetime
import gc
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    EXPERIMENTS_DIR, PROCESSED_DATA_DIR, OPENAI_API_KEY,
    LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, VECTOR_TOP_K,
)
from src.data_loader import (
    load_hotpotqa, load_2wikimultihopqa, load_musique,
    get_corpus_from_samples, save_samples, load_samples,
)
from src.utils import compute_f1, compute_exact_match, format_context, resolve_max_tokens_param, supports_temperature
from src.baselines import METHOD_VECTOR, METHOD_GRAPH, METHOD_HYBRID


BATCH_BASE_DIR = PROCESSED_DATA_DIR / "batch"

DATASET_LOADERS = {
    "hotpotqa": load_hotpotqa,
    "2wikimultihopqa": load_2wikimultihopqa,
    "musique": load_musique,
}

# Prompt templates (same as batch_labels.py / vector_rag.py / graph_rag.py)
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
#  prepare — load datasets, build indices, cache retrieval contexts
# ------------------------------------------------------------------ #

def cmd_prepare(args):
    """Load datasets, build RAG indices, run retrieval, cache contexts."""
    from tqdm import tqdm
    from src.vector_rag import VectorRAG
    from src.graph_rag import GraphRAG

    batch_dir = _get_batch_dir(args.tag)
    datasets = args.datasets
    num_samples = args.samples
    vector_top_k = args.vector_top_k
    graph_max_docs = args.graph_max_docs
    hybrid_max_docs = args.hybrid_max_docs

    all_cache = []

    for dataset_name in datasets:
        if dataset_name not in DATASET_LOADERS:
            print(f"WARNING: Unknown dataset '{dataset_name}', skipping")
            continue

        ds_cache_path = batch_dir / f"retrieval_cache_{dataset_name}.jsonl"

        # Check for existing cache
        if ds_cache_path.exists() and not args.no_resume:
            with open(ds_cache_path, "r", encoding="utf-8") as f:
                existing = sum(1 for _ in f)
            if existing >= num_samples:
                print(f"  {dataset_name}: cache already has {existing} samples, skipping")
                continue
            print(f"  {dataset_name}: resuming from {existing} samples")

        print(f"\n{'#'*60}")
        print(f"Preparing {dataset_name} (n={num_samples})")
        print(f"{'#'*60}")

        # Load dataset
        loader = DATASET_LOADERS[dataset_name]
        samples = loader(split="validation", num_samples=num_samples)
        print(f"Loaded {len(samples)} samples")

        # Compact contexts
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

        # Build corpus
        corpus = get_corpus_from_samples(samples)
        collection_name = f"cross_eval_{dataset_name}"

        # Build Vector RAG
        print(f"\n  Building Vector RAG index ({len(corpus)} docs)...")
        t0 = time.time()
        vector_rag = VectorRAG(collection_name=collection_name, rebuild_index=args.rebuild_index)
        if vector_rag.collection.count() == 0:
            vector_rag.index_documents(corpus)
        else:
            print(f"  Using existing index ({vector_rag.collection.count()} chunks)")
        print(f"  Vector index ready in {time.time()-t0:.1f}s")

        # Build Graph RAG
        print(f"  Building Knowledge Graph...")
        t0 = time.time()
        graph_rag = GraphRAG()
        triplet_cache = str(PROCESSED_DATA_DIR / f"triplet_cache_{dataset_name}.json")
        graph_rag.index_documents(corpus, triplet_cache_path=triplet_cache)
        print(f"  KG built in {time.time()-t0:.1f}s "
              f"({graph_rag.graph.number_of_nodes()} nodes, "
              f"{graph_rag.graph.number_of_edges()} edges)")

        gc.collect()

        # Free context memory from samples
        for sample in samples:
            sample.pop("context", None)
            sample.pop("supporting_facts", None)
        gc.collect()

        # Run retrieval for all samples
        print(f"\n  Retrieving contexts for {len(samples)} samples...")

        def _retrieve_one(sample):
            question = sample["question"]
            answer = sample["answer"]

            v_docs, v_time = vector_rag.retrieve(question, vector_top_k)
            g_docs, g_time = graph_rag.retrieve(
                question, max_docs=graph_max_docs,
                allow_llm_extraction=True, allow_fallback=False
            )

            # Hybrid merge
            h_docs = []
            for doc in v_docs + g_docs:
                if doc not in h_docs:
                    h_docs.append(doc)
                if len(h_docs) >= hybrid_max_docs:
                    break

            return {
                "id": sample.get("id", ""),
                "question": question,
                "answer": answer,
                "dataset": dataset_name,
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
                "vector_has_answer": any(answer.lower() in doc.lower() for doc in v_docs) if answer else False,
                "graph_has_answer": any(answer.lower() in doc.lower() for doc in g_docs) if answer else False,
                "hybrid_has_answer": any(answer.lower() in doc.lower() for doc in h_docs) if answer else False,
            }

        cache_file = open(ds_cache_path, "w", encoding="utf-8")
        written = 0

        with ThreadPoolExecutor(max_workers=8) as pool:
            pbar = tqdm(total=len(samples), desc=f"  {dataset_name}")
            in_flight = {}
            next_idx = 0
            result_buffer = {}

            while next_idx < len(samples) and len(in_flight) < 8:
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
                        print(f"\n    Error on sample {abs_idx}: {e}")

                    pbar.update(1)

                    if next_idx < len(samples):
                        fut = pool.submit(_retrieve_one, samples[next_idx])
                        in_flight[fut] = next_idx
                        next_idx += 1

                    while written in result_buffer:
                        cache_file.write(json.dumps(result_buffer.pop(written)) + "\n")
                        written += 1

            pbar.close()

        # Flush remaining
        while written in result_buffer:
            cache_file.write(json.dumps(result_buffer.pop(written)) + "\n")
            written += 1
        cache_file.close()

        print(f"  Cached {written} retrieval results to {ds_cache_path}")

        # Cleanup
        del vector_rag, graph_rag
        gc.collect()

    # Save metadata
    meta = {
        "tag": args.tag,
        "datasets": datasets,
        "samples_per_dataset": num_samples,
        "vector_top_k": vector_top_k,
        "graph_max_docs": graph_max_docs,
        "hybrid_max_docs": hybrid_max_docs,
        "prepared_at": datetime.datetime.now().isoformat(),
    }
    (batch_dir / "prepare_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nPreparation complete. Run 'submit' to send to Batch API.")


# ------------------------------------------------------------------ #
#  submit — build JSONL from caches, upload, start batch
# ------------------------------------------------------------------ #

def cmd_submit(args):
    """Build batch JSONL from retrieval caches and submit to OpenAI."""
    from openai import OpenAI

    batch_dir = _get_batch_dir(args.tag)
    jsonl_path = batch_dir / "batch_requests.jsonl"
    state_path = batch_dir / "batch_state.json"

    llm_model = args.llm_model

    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("batch_id"):
            print(f"Batch already submitted: {state['batch_id']}")
            print("Delete batch_state.json to re-submit.")
            return

    # Load all retrieval caches
    all_cache = []
    for cache_file in sorted(batch_dir.glob("retrieval_cache_*.jsonl")):
        ds_name = cache_file.stem.replace("retrieval_cache_", "")
        with open(cache_file, "r", encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                entry["dataset"] = ds_name
                all_cache.append(entry)
    print(f"Loaded {len(all_cache)} retrieval results across datasets")

    if not all_cache:
        raise RuntimeError("No retrieval caches found. Run 'prepare' first.")

    # Determine correct max_tokens parameter
    max_tokens_key = resolve_max_tokens_param(llm_model)

    # Build JSONL — 3 requests per sample (vector, graph, hybrid)
    request_count = 0
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for i, sample in enumerate(all_cache):
            question = sample["question"]
            ds = sample["dataset"]

            for method, ctx_key, prompt_tmpl in [
                ("vector", "vector_context", VECTOR_PROMPT),
                ("graph", "graph_context", GRAPH_PROMPT),
                ("hybrid", "hybrid_context", VECTOR_PROMPT),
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
                    "custom_id": f"{ds}_{i}_{method}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": body,
                }
                f.write(json.dumps(req) + "\n")
                request_count += 1

    file_size_mb = jsonl_path.stat().st_size / (1024 * 1024)
    print(f"Created {request_count} requests ({file_size_mb:.1f} MB)")

    if file_size_mb > 95:
        print("WARNING: File close to 100 MB limit. Reduce --samples.")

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
            "type": "cross_dataset_eval",
            "llm_model": llm_model,
            "samples": str(len(all_cache)),
        },
    )
    print(f"Batch created: {batch.id}")
    print(f"Status: {batch.status}")

    state = {
        "batch_id": batch.id,
        "input_file_id": batch_file.id,
        "status": batch.status,
        "llm_model": llm_model,
        "num_samples": len(all_cache),
        "num_requests": request_count,
        "submitted_at": datetime.datetime.now().isoformat(),
    }
    state_path.write_text(json.dumps(state, indent=2))
    print(f"\nBatch state saved. Run 'status' to check progress.")


# ------------------------------------------------------------------ #
#  status — check batch progress
# ------------------------------------------------------------------ #

def cmd_status(args):
    """Check batch status."""
    from openai import OpenAI

    batch_dir = _get_batch_dir(args.tag)
    state_path = batch_dir / "batch_state.json"

    if not state_path.exists():
        raise RuntimeError("No batch state found. Run 'submit' first.")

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
        print(f"\nBatch complete! Run 'process' to generate results.")
    elif batch.status == "failed":
        print(f"\nBatch failed!")
    elif batch.status in ("in_progress", "finalizing"):
        if batch.request_counts.completed > 0:
            pct = batch.request_counts.completed / batch.request_counts.total * 100
            print(f"\n{pct:.1f}% complete")


# ------------------------------------------------------------------ #
#  process — download results, compute F1/EM, generate tables
# ------------------------------------------------------------------ #

def cmd_process(args):
    """Download batch results and generate evaluation tables."""
    from openai import OpenAI

    batch_dir = _get_batch_dir(args.tag)
    state_path = batch_dir / "batch_state.json"
    results_path = batch_dir / "batch_results.jsonl"
    exp_dir = args.exp_dir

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

    # Load retrieval caches and group by dataset
    datasets_data = {}
    for cache_file in sorted(batch_dir.glob("retrieval_cache_*.jsonl")):
        ds_name = cache_file.stem.replace("retrieval_cache_", "")
        samples = []
        with open(cache_file, "r", encoding="utf-8") as f:
            for line in f:
                samples.append(json.loads(line))
        datasets_data[ds_name] = samples

    # Load router for AdaptiveRAG routing decisions
    router = _load_router(exp_dir) if exp_dir else None

    # Compute global index offsets (submit uses global `i` across all datasets)
    # The caches are loaded alphabetically by filename, matching the submit order.
    all_cache = []
    for cache_file in sorted(batch_dir.glob("retrieval_cache_*.jsonl")):
        with open(cache_file, "r", encoding="utf-8") as f:
            for line in f:
                all_cache.append(json.loads(line))
    ds_offsets = {}
    offset = 0
    for cache_file in sorted(batch_dir.glob("retrieval_cache_*.jsonl")):
        ds = cache_file.stem.replace("retrieval_cache_", "")
        ds_offsets[ds] = offset
        offset += len(datasets_data[ds])

    # Process results per dataset
    all_results = {}

    for ds_name, samples in datasets_data.items():
        print(f"\n{'='*60}")
        print(f"Processing: {ds_name} ({len(samples)} samples)")
        print(f"{'='*60}")

        ds_results = _process_dataset(
            ds_name, samples, answers, router,
            global_offset=ds_offsets.get(ds_name, 0),
        )
        all_results[ds_name] = ds_results

    # Print summary table
    _print_summary_table(all_results)

    # Generate LaTeX table
    latex = _generate_latex_table(all_results)

    # Save results
    save_dir = EXPERIMENTS_DIR / exp_dir / "cross_dataset" if exp_dir else batch_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "metadata": {
            "tag": args.tag,
            "exp_dir": exp_dir,
            "llm_model": state["llm_model"],
            "processed_at": datetime.datetime.now().isoformat(),
        },
        "results": all_results,
        "latex_table": latex,
    }

    summary_path = save_dir / "cross_dataset_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved: {summary_path}")

    latex_path = save_dir / "cross_dataset_table.tex"
    with open(latex_path, "w") as f:
        f.write("% Auto-generated cross-dataset evaluation table\n\n")
        f.write(latex)
    print(f"LaTeX table saved: {latex_path}")


def _load_router(exp_dir: str):
    """Load trained AdaptiveRouter."""
    from src.router import AdaptiveRouter

    base = EXPERIMENTS_DIR / exp_dir
    for candidate in [
        "router_binary_smote_focal.pt", "router_binary_smote.pt",
        "router_binary.pt", "router_model_smote_focal.pt", "router_model.pt",
    ]:
        p = base / candidate
        if p.exists():
            print(f"Loading router: {p}")
            return AdaptiveRouter(model_path=str(p))
    print("WARNING: No router model found")
    return None


def _process_dataset(ds_name, samples, answers, router=None, global_offset=0):
    """Compute F1/EM for all methods on one dataset."""
    # For each sample, get the 3 answers and compute F1/EM
    per_sample = []
    for i, sample in enumerate(samples):
        gt = sample["answer"]
        gi = i + global_offset  # global index used in custom_id

        v_answer = answers.get(f"{ds_name}_{gi}_vector", "unknown")
        g_answer = answers.get(f"{ds_name}_{gi}_graph", "unknown")
        h_answer = answers.get(f"{ds_name}_{gi}_hybrid", "unknown")

        v_f1 = compute_f1(v_answer, gt)
        g_f1 = compute_f1(g_answer, gt)
        h_f1 = compute_f1(h_answer, gt)

        v_em = compute_exact_match(v_answer, gt)
        g_em = compute_exact_match(g_answer, gt)
        h_em = compute_exact_match(h_answer, gt)

        entry = {
            "id": sample.get("id", ""),
            "question": sample["question"],
            "answer": gt,
            "vector_f1": v_f1, "graph_f1": g_f1, "hybrid_f1": h_f1,
            "vector_em": v_em, "graph_em": g_em, "hybrid_em": h_em,
            "vector_answer": v_answer, "graph_answer": g_answer, "hybrid_answer": h_answer,
            "vector_retrieval_ms": sample.get("vector_retrieval_ms", 0),
            "graph_retrieval_ms": sample.get("graph_retrieval_ms", 0),
        }

        # AdaptiveRAG routing decision
        if router is not None:
            try:
                decision, _ = router.route(sample["question"])
            except Exception:
                decision = METHOD_VECTOR

            # Binary router returns VECTOR_SUFFICIENT / GRAPH_NEEDED
            # Map: VECTOR_SUFFICIENT → vector, GRAPH_NEEDED → hybrid
            dec_lower = decision.lower()
            if decision == METHOD_VECTOR or "vector" in dec_lower:
                entry["adaptive_f1"] = v_f1
                entry["adaptive_em"] = v_em
            elif decision == METHOD_GRAPH or "graph" in dec_lower:
                entry["adaptive_f1"] = h_f1  # graph_needed → use hybrid
                entry["adaptive_em"] = h_em
            else:
                entry["adaptive_f1"] = h_f1
                entry["adaptive_em"] = h_em
            entry["adaptive_decision"] = decision

        # Cascade: if vector retrieval found the answer, use vector; else hybrid
        vec_has = sample.get("vector_has_answer", False)
        if vec_has:
            entry["cascade_f1"] = v_f1
            entry["cascade_em"] = v_em
            entry["cascade_decision"] = "VECTOR"
        else:
            entry["cascade_f1"] = h_f1
            entry["cascade_em"] = h_em
            entry["cascade_decision"] = "HYBRID"

        # Oracle: pick best method per sample
        best_f1 = max(v_f1, g_f1, h_f1)
        best_em = max(v_em, g_em, h_em)
        entry["oracle_f1"] = best_f1
        entry["oracle_em"] = best_em

        per_sample.append(entry)

    n = len(per_sample)

    # Aggregate
    methods = {
        "Always-Vector": ("vector_f1", "vector_em"),
        "Always-Graph": ("graph_f1", "graph_em"),
        "Always-Hybrid": ("hybrid_f1", "hybrid_em"),
        "Oracle": ("oracle_f1", "oracle_em"),
    }

    results = {}
    for method_name, (f1_key, em_key) in methods.items():
        avg_f1 = sum(s[f1_key] for s in per_sample) / n if n else 0
        avg_em = sum(s[em_key] for s in per_sample) / n if n else 0
        results[method_name] = {
            "avg_f1": round(avg_f1, 4),
            "avg_em": round(avg_em, 4),
            "samples": n,
        }
        print(f"  {method_name:20s}  F1={avg_f1:.4f}  EM={avg_em:.4f}")

    # Cascade baseline
    if "cascade_f1" in per_sample[0]:
        casc_f1 = sum(s["cascade_f1"] for s in per_sample) / n
        casc_em = sum(s["cascade_em"] for s in per_sample) / n
        casc_decisions = [s["cascade_decision"] for s in per_sample]
        casc_dist = {}
        for d in casc_decisions:
            casc_dist[d] = casc_dist.get(d, 0) + 1
        results["Cascade"] = {
            "avg_f1": round(casc_f1, 4),
            "avg_em": round(casc_em, 4),
            "samples": n,
            "routing_distribution": casc_dist,
            "routing_pcts": {k: round(v / n * 100, 1) for k, v in casc_dist.items()},
        }
        print(f"  {'Cascade':20s}  F1={casc_f1:.4f}  EM={casc_em:.4f}  "
              f"Routing: {results['Cascade']['routing_pcts']}")

    if router is not None and "adaptive_f1" in per_sample[0]:
        avg_f1 = sum(s["adaptive_f1"] for s in per_sample) / n
        avg_em = sum(s["adaptive_em"] for s in per_sample) / n

        # Routing distribution
        decisions = [s["adaptive_decision"] for s in per_sample]
        dist = {METHOD_VECTOR: 0, METHOD_GRAPH: 0, METHOD_HYBRID: 0}
        for d in decisions:
            dist[d] = dist.get(d, 0) + 1

        results["AdaptiveRAG"] = {
            "avg_f1": round(avg_f1, 4),
            "avg_em": round(avg_em, 4),
            "samples": n,
            "routing_distribution": dist,
            "routing_pcts": {k: round(v / n * 100, 1) for k, v in dist.items()},
        }
        print(f"  {'AdaptiveRAG':20s}  F1={avg_f1:.4f}  EM={avg_em:.4f}  "
              f"Routing: {results['AdaptiveRAG']['routing_pcts']}")

    return results


def _print_summary_table(all_results: dict):
    """Print formatted comparison table across datasets."""
    methods = set()
    for ds_results in all_results.values():
        methods.update(ds_results.keys())
    methods = sorted(methods)
    datasets = list(all_results.keys())

    print(f"\n{'='*80}")
    print("CROSS-DATASET EVALUATION SUMMARY")
    print(f"{'='*80}")

    header = f"{'Method':<20}"
    for ds in datasets:
        header += f" | {ds:^16}"
    print(header)

    subheader = f"{'':20}"
    for _ in datasets:
        subheader += f" | {'F1':>6} {'EM':>6}"
    print(subheader)
    print("-" * len(header))

    for method in methods:
        row = f"{method:<20}"
        for ds in datasets:
            r = all_results[ds].get(method)
            if r:
                row += f" | {r['avg_f1']:6.4f} {r['avg_em']:6.4f}"
            else:
                row += f" | {'---':>6} {'---':>6}"
        print(row)
    print(f"{'='*80}")


def _generate_latex_table(all_results: dict, caption: str = "") -> str:
    """Generate LaTeX table for cross-dataset results."""
    methods = set()
    for ds_results in all_results.values():
        methods.update(ds_results.keys())
    methods = sorted(methods)
    datasets = list(all_results.keys())

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{" + (caption or "Cross-dataset evaluation: F1 and EM on three multi-hop QA benchmarks.") + "}")
    lines.append(r"\label{tab:cross_dataset}")
    col_spec = "l" + "cc" * len(datasets)
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")

    header = r"Method"
    for ds in datasets:
        header += f" & \\multicolumn{{2}}{{c}}{{{ds}}}"
    header += r" \\"
    lines.append(header)

    subheader = ""
    for _ in datasets:
        subheader += r" & F1 & EM"
    subheader += r" \\"
    lines.append(subheader)
    lines.append(r"\midrule")

    for method in methods:
        row = method.replace("_", r"\_")
        for ds in datasets:
            r = all_results[ds].get(method)
            if r:
                row += f" & {r['avg_f1']:.3f} & {r['avg_em']:.3f}"
            else:
                row += " & --- & ---"
        row += r" \\"
        lines.append(f"  {row}")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


# ------------------------------------------------------------------ #
#  offline — retrieval-only or synchronous eval (no batch API)
# ------------------------------------------------------------------ #

def cmd_offline(args):
    """Run evaluation without batch API (retrieval-only or sync LLM)."""
    from src.end_to_end_eval import evaluate_method
    from src.baselines import (
        AlwaysVectorBaseline, AlwaysGraphBaseline,
        AlwaysHybridBaseline, HeuristicBaseline,
    )
    from src.vector_rag import VectorRAG
    from src.graph_rag import GraphRAG
    from src.hybrid_rag import HybridRAG

    router = _load_router(args.exp_dir) if args.exp_dir else None

    save_dir = EXPERIMENTS_DIR / args.exp_dir / "cross_dataset" if args.exp_dir else Path("cross_dataset_results")
    save_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for dataset_name in args.datasets:
        if dataset_name not in DATASET_LOADERS:
            continue

        print(f"\n{'#'*60}")
        print(f"Loading {dataset_name} (n={args.samples})...")
        print(f"{'#'*60}")

        samples = DATASET_LOADERS[dataset_name](split="validation", num_samples=args.samples)
        corpus = get_corpus_from_samples(samples)
        collection_name = f"cross_eval_{dataset_name}"

        print(f"  Building indices...")
        vector_rag = VectorRAG(collection_name=collection_name)
        if vector_rag.collection.count() == 0:
            vector_rag.index_documents(corpus)
        graph_rag = GraphRAG()
        graph_rag.index_documents(corpus)
        hybrid_rag = HybridRAG(vector_rag, graph_rag)

        ds_results = {}
        baselines = [
            ("Always-Vector", AlwaysVectorBaseline()),
            ("Always-Graph", AlwaysGraphBaseline()),
            ("Always-Hybrid", AlwaysHybridBaseline()),
            ("Heuristic", HeuristicBaseline()),
        ]

        for method_name, baseline in baselines:
            result = evaluate_method(
                samples=samples, method_name=method_name,
                route_fn=baseline.route,
                vector_rag=vector_rag, graph_rag=graph_rag, hybrid_rag=hybrid_rag,
                skip_llm=args.skip_llm,
            )
            ds_results[method_name] = {
                "avg_f1": round(result["avg_f1"], 4),
                "avg_em": round(result["avg_em"], 4),
                "samples": result["samples"],
            }
            print(f"  {method_name:20s}  F1={result['avg_f1']:.4f}  EM={result['avg_em']:.4f}")

        if router:
            def adaptive_route(query):
                decision, _ = router.route(query)
                return decision

            result = evaluate_method(
                samples=samples, method_name="AdaptiveRAG",
                route_fn=adaptive_route,
                vector_rag=vector_rag, graph_rag=graph_rag, hybrid_rag=hybrid_rag,
                skip_llm=args.skip_llm,
            )
            ds_results["AdaptiveRAG"] = {
                "avg_f1": round(result["avg_f1"], 4),
                "avg_em": round(result["avg_em"], 4),
                "samples": result["samples"],
                "routing_distribution": result["routing_distribution"],
            }
            print(f"  {'AdaptiveRAG':20s}  F1={result['avg_f1']:.4f}  EM={result['avg_em']:.4f}")

        all_results[dataset_name] = ds_results
        del vector_rag, graph_rag, hybrid_rag
        gc.collect()

    _print_summary_table(all_results)

    summary_path = save_dir / "cross_dataset_summary.json"
    with open(summary_path, "w") as f:
        json.dump({"results": all_results, "skip_llm": args.skip_llm}, f, indent=2)
    print(f"\nSaved: {summary_path}")


# ------------------------------------------------------------------ #
#  CLI
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cross-dataset evaluation (Batch API or offline)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # prepare
    p = sub.add_parser("prepare", help="Load datasets, build indices, cache retrieval")
    p.add_argument("--tag", type=str, required=True, help="Batch tag (e.g. cross_v1)")
    p.add_argument("--datasets", nargs="+",
                    default=["hotpotqa", "2wikimultihopqa", "musique"])
    p.add_argument("--samples", type=int, default=200, help="Samples per dataset")
    p.add_argument("--vector-top-k", type=int, default=VECTOR_TOP_K)
    p.add_argument("--graph-max-docs", type=int, default=10)
    p.add_argument("--hybrid-max-docs", type=int, default=12)
    p.add_argument("--rebuild-index", action="store_true")
    p.add_argument("--no-resume", action="store_true")

    # submit
    p = sub.add_parser("submit", help="Build JSONL, upload, start batch")
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--llm-model", type=str, default=LLM_MODEL,
                   help=f"LLM model for answers (default: {LLM_MODEL})")

    # status
    p = sub.add_parser("status", help="Check batch progress")
    p.add_argument("--tag", type=str, required=True)

    # process
    p = sub.add_parser("process", help="Download results, generate evaluation")
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--exp-dir", type=str, default="5k_v2",
                   help="Experiment dir with router model")

    # offline (no batch API)
    p = sub.add_parser("offline", help="Run without batch API (retrieval-only or sync)")
    p.add_argument("--exp-dir", type=str, default="5k_v2")
    p.add_argument("--datasets", nargs="+",
                    default=["hotpotqa", "2wikimultihopqa", "musique"])
    p.add_argument("--samples", type=int, default=200)
    p.add_argument("--skip-llm", action="store_true",
                   help="Retrieval-only mode (no LLM, no API cost)")

    args = parser.parse_args()

    if args.command == "prepare":
        cmd_prepare(args)
    elif args.command == "submit":
        cmd_submit(args)
    elif args.command == "status":
        cmd_status(args)
    elif args.command == "process":
        cmd_process(args)
    elif args.command == "offline":
        cmd_offline(args)
