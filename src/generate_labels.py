"""
Generate training labels by running both RAG systems on queries.
Labels: VECTOR (0), GRAPH (1), HYBRID (2)
"""
import json
import time
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from tqdm import tqdm
import random

from .config import (
    PROCESSED_DATA_DIR, OPENAI_API_KEY, VECTOR_TOP_K,
    LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, GRAPH_HOPS,
    VECTOR_EMBEDDING_MODEL,
    CHUNK_SIZE, CHUNK_OVERLAP
)
from .data_loader import (
    load_hotpotqa, save_samples, load_samples,
    load_2wikimultihopqa, load_musique, load_multi_dataset
)
from .vector_rag import VectorRAG
from .graph_rag import GraphRAG
from .utils import compute_f1, compute_exact_match, format_context


# Label mapping
LABEL_VECTOR = 0
LABEL_GRAPH = 1
LABEL_HYBRID = 2
LABEL_UNSURE = -1

LABEL_NAMES = {
    LABEL_VECTOR: "VECTOR",
    LABEL_GRAPH: "GRAPH",
    LABEL_HYBRID: "HYBRID",
    LABEL_UNSURE: "UNSURE"
}


def evaluate_answer(prediction: str, ground_truth: str) -> Dict[str, float]:
    """Compute evaluation metrics for a single answer."""
    return {
        "f1": compute_f1(prediction, ground_truth),
        "em": compute_exact_match(prediction, ground_truth)
    }


def determine_label(
    vector_f1: float,
    graph_f1: float,
    hybrid_f1: float,
    threshold: float = 0.05
) -> int:
    """
    Determine the best retrieval method based on F1 scores.

    Args:
        vector_f1: F1 score from Vector RAG
        graph_f1: F1 score from GraphRAG
        threshold: Minimum difference to prefer one over another

    Returns:
        Label: VECTOR (0), GRAPH (1), or HYBRID (2)
    """
    best_vg = max(vector_f1, graph_f1)
    best_all = max(vector_f1, graph_f1, hybrid_f1)

    # If everything fails, mark as UNSURE
    if best_all <= 0:
        return LABEL_UNSURE

    # If hybrid is the only one that works or clearly better
    if hybrid_f1 > 0 and best_vg == 0:
        return LABEL_HYBRID
    if hybrid_f1 >= best_vg + threshold:
        return LABEL_HYBRID

    # If both vector and graph are close, prefer cheaper (Vector)
    if vector_f1 > 0 and graph_f1 > 0 and abs(vector_f1 - graph_f1) < threshold:
        return LABEL_VECTOR

    # Otherwise pick the best of vector vs graph
    return LABEL_VECTOR if vector_f1 >= graph_f1 else LABEL_GRAPH


# Binary labeling constants
LABEL_VECTOR_SUFFICIENT = 0
LABEL_GRAPH_NEEDED = 1

BINARY_LABEL_NAMES = {
    LABEL_VECTOR_SUFFICIENT: "VECTOR_SUFFICIENT",
    LABEL_GRAPH_NEEDED: "GRAPH_NEEDED",
    LABEL_UNSURE: "UNSURE"
}


def determine_label_binary(
    vector_f1: float,
    graph_f1: float,
    hybrid_f1: float = 0.0,
    margin: float = 0.05
) -> int:
    """
    Binary labeling: VECTOR_SUFFICIENT vs GRAPH_NEEDED.

    Simplifies the 3-class problem into a binary decision, addressing the
    severe class imbalance of the original formulation.

    GRAPH_NEEDED when graph retrieval provides meaningfully better results.
    VECTOR_SUFFICIENT when vector retrieval is good enough (cheaper/faster).

    Args:
        vector_f1: F1 score from Vector RAG
        graph_f1: F1 score from GraphRAG
        hybrid_f1: F1 score from Hybrid (used only for unsure detection)
        margin: How much better graph must be to warrant the extra cost.

    Returns:
        LABEL_VECTOR_SUFFICIENT (0), LABEL_GRAPH_NEEDED (1), or LABEL_UNSURE (-1)
    """
    best_all = max(vector_f1, graph_f1, hybrid_f1)

    # If everything fails, mark as UNSURE
    if best_all <= 0:
        return LABEL_UNSURE

    # Graph is needed when it's meaningfully better than vector
    if graph_f1 > vector_f1 + margin:
        return LABEL_GRAPH_NEEDED

    # Otherwise vector is sufficient (cheaper, faster)
    return LABEL_VECTOR_SUFFICIENT


def generate_labels(
    num_samples: int = 2500,
    output_file: str = "training_labels.json",
    skip_llm: bool = False,
    batch_size: int = 100,
    multi_dataset: bool = False,
    dataset_config: Dict[str, int] = None,
    vector_top_k: int = VECTOR_TOP_K,
    graph_max_docs: int = 10,
    hybrid_max_docs: int = 12,
    collection_name: Optional[str] = None,
    rebuild_index: bool = False,
    resume: bool = True,
    split: str = "train",
    llm_model: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Generate training labels by evaluating both RAG systems.

    Args:
        num_samples: Number of samples to process (for single dataset mode)
        output_file: Output file name
        skip_llm: If True, only evaluate retrieval (no LLM calls)
        batch_size: Save checkpoint every N samples
        multi_dataset: If True, load from multiple datasets
        dataset_config: Dict mapping dataset name to number of samples
        llm_model: LLM model ID for answer generation (default: config.LLM_MODEL)

    Returns:
        List of labeled samples
    """
    effective_llm_model = llm_model or LLM_MODEL

    if multi_dataset:
        total = sum(dataset_config.values()) if dataset_config else 6000
        print(f"=== Generating Labels for {total} samples (multi-dataset) ===\n")
    else:
        print(f"=== Generating Labels for {num_samples} samples ===\n")

    print(f"LLM model: {effective_llm_model}")

    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set. Set it in .env.")

    # Check for existing progress
    output_path = PROCESSED_DATA_DIR / output_file
    existing_results = []
    start_idx = 0

    if resume and output_path.exists():
        with open(output_path, 'r', encoding='utf-8') as f:
            existing_results = json.load(f)
        # Backfill new fields for older runs
        for r in existing_results:
            r.setdefault("hybrid_f1", 0.0)
            r.setdefault("hybrid_answer", "")
            r.setdefault("hybrid_retrieval_ms", 0.0)
            r.setdefault("hybrid_num_docs", 0)
            r.setdefault("vector_has_answer", False)
            r.setdefault("graph_has_answer", False)
            r.setdefault("hybrid_has_answer", False)
            if "label_name" not in r:
                r["label_name"] = LABEL_NAMES.get(r.get("label", LABEL_UNSURE), "UNSURE")
        start_idx = len(existing_results)
        print(f"Resuming from sample {start_idx} (found {len(existing_results)} existing)")

    # Load samples
    if multi_dataset:
        if dataset_config is None:
            dataset_config = {
                "hotpotqa": 5000,
                "2wikimultihopqa": 3000,
                "musique": 1600
            }
        samples_file = f"multi_dataset_combined_{split}.json"
        samples_path = PROCESSED_DATA_DIR / samples_file

        if samples_path.exists():
            samples = load_samples(samples_file)
        else:
            print(f"Loading from multiple datasets (split={split})...")
            samples = load_multi_dataset(
                datasets=list(dataset_config.keys()),
                samples_per_dataset=dataset_config,
                split=split
            )
            save_samples(samples, samples_file)
    else:
        samples_file = f"hotpotqa_{num_samples}.json"
        samples_path = PROCESSED_DATA_DIR / samples_file

        if samples_path.exists():
            samples = load_samples(samples_file)
        else:
            print(f"Downloading {num_samples} HotpotQA samples (split={split})...")
            samples = load_hotpotqa(split=split, num_samples=num_samples)
            save_samples(samples, samples_file)

    # Shuffle samples for dataset diversity (deterministic seed for reproducibility)
    random.seed(42)
    random.shuffle(samples)
    print(f"Shuffled {len(samples)} samples (seed=42)")

    # Verify resume alignment: existing result IDs must match sample order
    if existing_results and start_idx > 0:
        if start_idx > len(samples):
            raise RuntimeError(
                f"Checkpoint has {start_idx} results but dataset only has {len(samples)} samples. "
                f"Dataset/config may have changed. Use --no-resume to start fresh."
            )
        for check_idx in range(start_idx):
            expected_id = samples[check_idx]["id"]
            actual_id = existing_results[check_idx]["id"]
            if expected_id != actual_id:
                raise RuntimeError(
                    f"Resume mismatch at index {check_idx}: "
                    f"expected sample '{expected_id}' but checkpoint has '{actual_id}'. "
                    f"Dataset/config may have changed. Use --no-resume to start fresh."
                )
        print(f"Resume verified: {start_idx} existing results match sample order")

    if start_idx >= len(samples):
        print("All samples already processed!")
        # Write metadata sidecar even on resume completion
        import datetime
        meta_path = output_path.with_suffix(".meta.json")
        if not meta_path.exists():
            metadata = {
                "generated_at": datetime.datetime.now().isoformat(),
                "llm_model": effective_llm_model,
                "llm_temperature": LLM_TEMPERATURE,
                "split": split,
                "multi_dataset": multi_dataset,
                "dataset_config_requested": dataset_config if multi_dataset else {"hotpotqa": num_samples},
                "actual_samples_loaded": len(samples),
                "actual_labels_generated": len(existing_results),
                "note": "metadata written on resume completion (no new labels generated)"
            }
            with open(meta_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            print(f"Config metadata saved to: {meta_path}")
        return existing_results

    # Keep only title/text inside each context entry while indexing.
    # This drops large sentence arrays from memory for large runs.
    for sample in samples:
        context = sample.get("context")
        if not context:
            continue
        compact_context = []
        for ctx in context:
            if not isinstance(ctx, dict):
                continue
            text = ctx.get("text")
            if text is None:
                sentences = ctx.get("sentences", [])
                text = " ".join(sentences) if isinstance(sentences, list) else str(sentences)
            compact_context.append({
                "title": ctx.get("title", ""),
                "text": text
            })
        sample["context"] = compact_context

    import gc
    gc.collect()
    print("Compacted sample contexts for indexing")

    # Build indices from a streaming corpus view to avoid materializing large lists.
    print("\nBuilding indices...")

    def iter_corpus_documents():
        seen_titles = set()
        doc_counter = 0
        for sample in samples:
            for ctx in sample.get("context", []):
                title = ctx.get("title", "")
                if title in seen_titles:
                    continue
                seen_titles.add(title)
                yield {
                    "doc_id": f"doc_{doc_counter}",
                    "title": title,
                    "text": ctx.get("text", "")
                }
                doc_counter += 1

    # Initialize RAG systems
    print("\n--- Initializing Vector RAG ---")
    if collection_name is None:
        if multi_dataset:
            parts = [f"{k}{dataset_config[k]}" for k in sorted(dataset_config.keys())]
            collection_name = "multi_" + "_".join(parts)
        else:
            collection_name = f"hotpotqa_{num_samples}"

    vector_rag = VectorRAG(collection_name=collection_name, rebuild_index=rebuild_index, llm_model=effective_llm_model)

    # Check if we need to index
    if vector_rag.collection.count() == 0:
        print("Indexing documents for Vector RAG...")
        vector_rag.index_documents(iter_corpus_documents())
    else:
        print(f"Using existing index with {vector_rag.collection.count()} chunks")

    print("\n--- Initializing GraphRAG ---")
    graph_rag = GraphRAG(llm_model=effective_llm_model)
    triplet_cache = str(PROCESSED_DATA_DIR / "triplet_cache.json")
    graph_rag.index_documents(iter_corpus_documents(), triplet_cache_path=triplet_cache)

    import gc; gc.collect()
    print("Index build complete")

    # Keep only fields needed for labeling to reduce RAM footprint during long runs.
    for sample in samples:
        sample.pop("context", None)
        sample.pop("supporting_facts", None)
    gc.collect()
    print("Freed per-sample context memory")

    # Process samples
    results = existing_results.copy()

    print(f"\n=== Processing samples {start_idx} to {len(samples)} ===\n")

    import datetime
    run_start_time = time.time()
    sample_times = []

    # --- Helper to process one sample (used by both serial and parallel paths) ---
    def _process_one_sample(sample, pool):
        """Process a single sample using a shared thread pool for LLM calls."""
        question = sample["question"]
        answer = sample["answer"]
        sample_start = time.time()

        # Retrieval (graph is fast/local, vector hits API)
        v_future = pool.submit(vector_rag.retrieve, question, vector_top_k)
        g_future = pool.submit(
            graph_rag.retrieve, question,
            max_docs=graph_max_docs,
            allow_llm_extraction=not skip_llm,
            allow_fallback=skip_llm
        )
        vector_docs, vector_retrieval_time = v_future.result()
        graph_docs, graph_retrieval_time = g_future.result()

        # Hybrid merge
        hybrid_docs = []
        for doc in vector_docs + graph_docs:
            if doc not in hybrid_docs:
                hybrid_docs.append(doc)
            if len(hybrid_docs) >= hybrid_max_docs:
                break

        if skip_llm:
            vector_has_answer = any(answer.lower() in doc.lower() for doc in vector_docs)
            graph_has_answer = any(answer.lower() in doc.lower() for doc in graph_docs)
            hybrid_has_answer = any(answer.lower() in doc.lower() for doc in hybrid_docs)
            vector_f1 = 1.0 if vector_has_answer else 0.0
            graph_f1 = 1.0 if graph_has_answer else 0.0
            hybrid_f1 = 1.0 if hybrid_has_answer else 0.0
            vector_answer = "[retrieval-only]"
            graph_answer = "[retrieval-only]"
            hybrid_answer = "[retrieval-only]"
        else:
            vector_context = format_context(vector_docs) if vector_docs else "No context found."
            graph_context = format_context(graph_docs) if graph_docs else "No context found."
            hybrid_context = format_context(hybrid_docs) if hybrid_docs else "No context found."

            # 3 LLM calls in parallel via shared pool
            v_gen = pool.submit(vector_rag.generate_answer, question, vector_context)
            g_gen = pool.submit(graph_rag.generate_answer, question, graph_context)
            h_gen = pool.submit(vector_rag.generate_answer, question, hybrid_context)
            vector_answer, _ = v_gen.result()
            graph_answer, _ = g_gen.result()
            hybrid_answer, _ = h_gen.result()

            vector_metrics = evaluate_answer(vector_answer, answer)
            graph_metrics = evaluate_answer(graph_answer, answer)
            hybrid_metrics = evaluate_answer(hybrid_answer, answer)
            vector_f1 = vector_metrics["f1"]
            graph_f1 = graph_metrics["f1"]
            hybrid_f1 = hybrid_metrics["f1"]
            vector_has_answer = any(answer.lower() in doc.lower() for doc in vector_docs)
            graph_has_answer = any(answer.lower() in doc.lower() for doc in graph_docs)
            hybrid_has_answer = any(answer.lower() in doc.lower() for doc in hybrid_docs)

        label = determine_label(vector_f1, graph_f1, hybrid_f1)
        sample_elapsed = time.time() - sample_start

        return {
            "id": sample["id"],
            "question": question,
            "answer": answer,
            "dataset": sample.get("dataset", "hotpotqa"),
            "type": sample.get("type", ""),
            "level": sample.get("level", ""),
            "vector_f1": vector_f1,
            "graph_f1": graph_f1,
            "hybrid_f1": hybrid_f1,
            "vector_answer": vector_answer,
            "graph_answer": graph_answer,
            "hybrid_answer": hybrid_answer,
            "vector_retrieval_ms": vector_retrieval_time,
            "graph_retrieval_ms": graph_retrieval_time,
            "hybrid_retrieval_ms": vector_retrieval_time + graph_retrieval_time,
            "vector_num_docs": len(vector_docs),
            "graph_num_docs": len(graph_docs),
            "hybrid_num_docs": len(hybrid_docs),
            "vector_has_answer": vector_has_answer,
            "graph_has_answer": graph_has_answer,
            "hybrid_has_answer": hybrid_has_answer,
            "label": label,
            "label_name": LABEL_NAMES.get(label, "UNSURE"),
            "_elapsed": sample_elapsed,
        }

    # --- Main processing loop: concurrent sample processing ---
    # Use a dedicated inner pool for LLM/retrieval calls so we don't deadlock.
    # Outer loop processes N samples concurrently; each sample's LLM calls
    # go to the inner pool.
    concurrent_samples = 4 if not skip_llm else 8
    inner_workers = 16  # handles retrieval + LLM calls from all concurrent samples
    print(f"Processing {concurrent_samples} samples concurrently "
          f"({inner_workers} inner workers, skip_llm={skip_llm})")

    pending_total = len(samples) - start_idx

    # Shared inner pool for all LLM/retrieval calls
    inner_pool = ThreadPoolExecutor(max_workers=inner_workers)

    # Submit a bounded number of outer tasks to avoid huge future queues.
    with ThreadPoolExecutor(max_workers=concurrent_samples) as outer_pool:
        result_buffer = {}
        pbar = tqdm(total=pending_total, desc="Generating labels")
        completed_count = 0
        in_flight = {}
        next_rel_idx = 0

        # Prime the queue
        while next_rel_idx < pending_total and len(in_flight) < concurrent_samples:
            abs_idx = start_idx + next_rel_idx
            fut = outer_pool.submit(_process_one_sample, samples[abs_idx], inner_pool)
            in_flight[fut] = next_rel_idx
            next_rel_idx += 1

        while in_flight:
            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for future in done:
                bi = in_flight.pop(future)
                try:
                    result = future.result()
                    elapsed = result.pop("_elapsed")
                    sample_times.append(elapsed)
                    result_buffer[bi] = result
                except Exception as e:
                    idx = start_idx + bi
                    print(f"\n  Error on sample {idx}: {e}")

                completed_count += 1
                pbar.update(1)

                # Keep queue full.
                if next_rel_idx < pending_total:
                    abs_idx = start_idx + next_rel_idx
                    fut = outer_pool.submit(_process_one_sample, samples[abs_idx], inner_pool)
                    in_flight[fut] = next_rel_idx
                    next_rel_idx += 1

                # Flush results in order
                while True:
                    next_idx = len(results) - len(existing_results)
                    if next_idx in result_buffer:
                        results.append(result_buffer.pop(next_idx))
                    else:
                        break

                # Save checkpoint
                total_done = len(results)
                if total_done > 0 and total_done % batch_size == 0:
                    with open(output_path, 'w', encoding='utf-8') as f:
                        json.dump(results, f, indent=2)
                    elapsed_t = time.time() - run_start_time
                    avg_per_sample = elapsed_t / completed_count
                    remaining = avg_per_sample * (pending_total - completed_count)
                    print(f"\n  Checkpoint at {total_done} | "
                          f"Elapsed: {elapsed_t/60:.1f}min | "
                          f"Avg: {avg_per_sample:.1f}s/sample | "
                          f"ETA: {remaining/60:.1f}min")

        pbar.close()

    inner_pool.shutdown(wait=False)

    # Flush any remaining buffered results
    while True:
        next_idx = len(results) - len(existing_results)
        if next_idx in result_buffer:
            results.append(result_buffer.pop(next_idx))
        else:
            break

    # Final save
    total_run_time = time.time() - run_start_time
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    # Print statistics
    print("\n" + "="*50)
    print("Label Generation Complete!")
    print("="*50)

    if not results:
        print("\nNo successful samples. Check model/temperature settings or API errors.")
        # Still write metadata for failed runs
        meta_path = output_path.with_suffix(".meta.json")
        metadata = {
            "generated_at": datetime.datetime.now().isoformat(),
            "total_run_time_seconds": round(total_run_time, 1),
            "actual_samples_loaded": len(samples),
            "actual_labels_generated": 0,
            "shuffle_seed": 42,
            "status": "failed_no_results",
        }
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        return results

    # Label distribution
    label_counts = {LABEL_VECTOR: 0, LABEL_GRAPH: 0, LABEL_HYBRID: 0, LABEL_UNSURE: 0}
    for r in results:
        label_counts[r["label"]] += 1

    print(f"\nTotal samples: {len(results)}")
    print(f"  VECTOR: {label_counts[LABEL_VECTOR]} ({100*label_counts[LABEL_VECTOR]/len(results):.1f}%)")
    print(f"  GRAPH:  {label_counts[LABEL_GRAPH]} ({100*label_counts[LABEL_GRAPH]/len(results):.1f}%)")
    print(f"  HYBRID: {label_counts[LABEL_HYBRID]} ({100*label_counts[LABEL_HYBRID]/len(results):.1f}%)")
    print(f"  UNSURE: {label_counts[LABEL_UNSURE]} ({100*label_counts[LABEL_UNSURE]/len(results):.1f}%)")

    # F1 scores
    avg_vector_f1 = sum(r.get("vector_f1", 0.0) for r in results) / len(results)
    avg_graph_f1 = sum(r.get("graph_f1", 0.0) for r in results) / len(results)
    avg_hybrid_f1 = sum(r.get("hybrid_f1", 0.0) for r in results) / len(results)
    print(f"\nAverage F1:")
    print(f"  Vector RAG: {avg_vector_f1:.3f}")
    print(f"  GraphRAG:   {avg_graph_f1:.3f}")
    print(f"  HybridRAG:  {avg_hybrid_f1:.3f}")

    # Retrieval timing
    new_results = results[start_idx:]  # Only newly generated
    if new_results:
        avg_vec_ret = sum(r.get("vector_retrieval_ms", 0) for r in new_results) / len(new_results)
        avg_graph_ret = sum(r.get("graph_retrieval_ms", 0) for r in new_results) / len(new_results)
        print(f"\nAvg Retrieval Latency:")
        print(f"  Vector: {avg_vec_ret:.1f}ms")
        print(f"  Graph:  {avg_graph_ret:.1f}ms")

    # Timing summary
    print(f"\nTiming:")
    print(f"  Total run time: {total_run_time/60:.1f} min ({total_run_time:.0f}s)")
    if sample_times:
        print(f"  Avg per sample: {sum(sample_times)/len(sample_times):.2f}s")
        print(f"  Samples processed this run: {len(sample_times)}")
        print(f"  Throughput: {len(sample_times)/total_run_time*60:.1f} samples/min")

    # Per-dataset breakdown
    ds_stats = {}
    for r in results:
        ds = r.get("dataset", "unknown")
        if ds not in ds_stats:
            ds_stats[ds] = {"count": 0, "vector_f1": 0, "graph_f1": 0, "hybrid_f1": 0}
        ds_stats[ds]["count"] += 1
        ds_stats[ds]["vector_f1"] += r.get("vector_f1", 0)
        ds_stats[ds]["graph_f1"] += r.get("graph_f1", 0)
        ds_stats[ds]["hybrid_f1"] += r.get("hybrid_f1", 0)

    print(f"\nPer-dataset breakdown:")
    for ds, stats in sorted(ds_stats.items()):
        n = stats["count"]
        print(f"  {ds} ({n} samples): "
              f"VecF1={stats['vector_f1']/n:.3f} | "
              f"GraphF1={stats['graph_f1']/n:.3f} | "
              f"HybridF1={stats['hybrid_f1']/n:.3f}")

    print(f"\nSaved to: {output_path}")

    # Save config metadata sidecar for reproducibility
    meta_path = output_path.with_suffix(".meta.json")
    metadata = {
        "generated_at": datetime.datetime.now().isoformat(),
        "total_run_time_seconds": round(total_run_time, 1),
        "avg_seconds_per_sample": round(sum(sample_times)/len(sample_times), 2) if sample_times else 0,
        "throughput_samples_per_min": round(len(sample_times)/total_run_time*60, 1) if total_run_time > 0 else 0,
        "llm_model": effective_llm_model,
        "llm_temperature": LLM_TEMPERATURE,
        "llm_max_tokens": LLM_MAX_TOKENS,
        "vector_embedding_model": VECTOR_EMBEDDING_MODEL,
        "vector_top_k": vector_top_k,
        "graph_hops": GRAPH_HOPS,
        "graph_max_docs": graph_max_docs,
        "hybrid_max_docs": hybrid_max_docs,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "skip_llm": skip_llm,
        "shuffle_seed": 42,
        "split": split,
        "multi_dataset": multi_dataset,
        "dataset_config_requested": dataset_config if multi_dataset else {"hotpotqa": num_samples},
        "actual_samples_loaded": len(samples),
        "actual_labels_generated": len(results),
        "collection_name": collection_name,
        "label_distribution": {LABEL_NAMES[k]: v for k, v in label_counts.items()},
        "avg_f1": {"vector": round(avg_vector_f1, 4), "graph": round(avg_graph_f1, 4), "hybrid": round(avg_hybrid_f1, 4)},
        "per_dataset": {ds: {"count": s["count"], "avg_vector_f1": round(s["vector_f1"]/s["count"], 4), "avg_graph_f1": round(s["graph_f1"]/s["count"], 4), "avg_hybrid_f1": round(s["hybrid_f1"]/s["count"], 4)} for ds, s in ds_stats.items()},
    }
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Config metadata saved to: {meta_path}")

    return results


def save_validation_split(
    dataset_config: Dict[str, int],
    output_file: str = "validation_samples.json",
    seed: int = 42
):
    """
    Save a separate validation split (from the 'validation' split of each dataset).
    These samples are guaranteed non-overlapping with training data since they come
    from different dataset splits.

    Args:
        dataset_config: Dict mapping dataset name to number of validation samples
        output_file: Output filename for validation samples
        seed: Random seed for shuffling
    """
    output_path = PROCESSED_DATA_DIR / output_file

    if output_path.exists():
        with open(output_path, 'r', encoding='utf-8') as f:
            existing = json.load(f)
        print(f"Validation split already exists: {output_path} ({len(existing)} samples)")
        return existing

    print(f"\n=== Saving Validation Split ===")
    print(f"Loading from 'validation' split of each dataset...")

    samples = load_multi_dataset(
        datasets=list(dataset_config.keys()),
        samples_per_dataset=dataset_config,
        split="validation"
    )

    # Shuffle with fixed seed
    random.seed(seed)
    random.shuffle(samples)
    print(f"Shuffled {len(samples)} validation samples (seed={seed})")

    save_samples(samples, output_file)

    # Print distribution
    ds_counts = {}
    for s in samples:
        ds = s.get("dataset", "unknown")
        ds_counts[ds] = ds_counts.get(ds, 0) + 1
    print(f"\nValidation split distribution:")
    for ds, count in sorted(ds_counts.items()):
        print(f"  {ds}: {count}")

    return samples


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate training labels for router")
    parser.add_argument("--num-samples", type=int, default=2500, help="Number of samples (single dataset)")
    parser.add_argument("--skip-llm", action="store_true", help="Skip LLM, use retrieval heuristics")
    parser.add_argument("--output", type=str, default="training_labels.json", help="Output file")
    parser.add_argument("--multi-dataset", action="store_true", help="Load from multiple datasets")
    parser.add_argument("--vector-top-k", type=int, default=VECTOR_TOP_K, help="Vector top-k")
    parser.add_argument("--graph-max-docs", type=int, default=10, help="Graph max docs")
    parser.add_argument("--hybrid-max-docs", type=int, default=12, help="Hybrid max docs")
    parser.add_argument("--collection-name", type=str, default=None, help="Chroma collection name")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild vector index")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing output file")
    parser.add_argument("--split", type=str, default="train",
                        help="Dataset split to use for label generation (default: train)")
    parser.add_argument("--hotpotqa", type=int, default=5000, help="HotpotQA samples (multi-dataset mode)")
    parser.add_argument("--wikimultihop", type=int, default=3000, help="2WikiMultiHopQA samples")
    parser.add_argument("--musique", type=int, default=1600, help="MuSiQue samples")
    parser.add_argument("--save-val-split", action="store_true",
                        help="Also save a validation split from val splits of each dataset")
    parser.add_argument("--val-hotpotqa", type=int, default=2000, help="HotpotQA validation samples")
    parser.add_argument("--val-musique", type=int, default=1000, help="MuSiQue validation samples")
    parser.add_argument("--val-output", type=str, default="validation_samples.json",
                        help="Output file for validation split")
    parser.add_argument("--llm-model", type=str, default=None,
                        help="LLM model ID for answer generation (default: config.LLM_MODEL)")

    args = parser.parse_args()

    # Save validation split if requested
    if args.save_val_split:
        val_config = {
            "hotpotqa": args.val_hotpotqa,
            "musique": args.val_musique
        }
        # Include 2wiki if requested with non-zero count
        if args.wikimultihop > 0:
            val_config["2wikimultihopqa"] = min(args.wikimultihop, 500)
        save_validation_split(
            dataset_config=val_config,
            output_file=args.val_output
        )

    if args.multi_dataset:
        dataset_config = {
            "hotpotqa": args.hotpotqa,
            "2wikimultihopqa": args.wikimultihop,
            "musique": args.musique
        }
        results = generate_labels(
            output_file=args.output,
            skip_llm=args.skip_llm,
            multi_dataset=True,
            dataset_config=dataset_config,
            vector_top_k=args.vector_top_k,
            graph_max_docs=args.graph_max_docs,
            hybrid_max_docs=args.hybrid_max_docs,
            collection_name=args.collection_name,
            rebuild_index=args.rebuild_index,
            resume=not args.no_resume,
            split=args.split,
            llm_model=args.llm_model
        )
    else:
        results = generate_labels(
            num_samples=args.num_samples,
            output_file=args.output,
            skip_llm=args.skip_llm,
            vector_top_k=args.vector_top_k,
            graph_max_docs=args.graph_max_docs,
            hybrid_max_docs=args.hybrid_max_docs,
            collection_name=args.collection_name,
            rebuild_index=args.rebuild_index,
            resume=not args.no_resume,
            split=args.split,
            llm_model=args.llm_model
        )
