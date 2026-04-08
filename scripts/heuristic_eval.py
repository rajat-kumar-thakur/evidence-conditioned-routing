#!/usr/bin/env python
"""
Evaluate the rule-based HeuristicBaseline on the router validation set.
Compares against the MLP router to justify the learned approach.
"""
import sys
import json
import os
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import EXPERIMENTS_DIR, PROCESSED_DATA_DIR


def main():
    exp_dir = EXPERIMENTS_DIR / "5k_v2"

    # Load labels and IDs
    labels = np.load(exp_dir / "router_training_labels.npy")
    with open(exp_dir / "router_training_ids.json", encoding="utf-8") as f:
        sample_ids = json.load(f)

    # Collapse 3-class to binary
    if set(np.unique(labels).tolist()) - {0, 1}:
        labels = (labels > 0).astype(int)

    # Reproduce the exact val split
    indices = np.arange(len(labels))
    idx_train, idx_val = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=labels
    )
    y_val = labels[idx_val]
    val_ids = [sample_ids[i] for i in idx_val]

    # Load original questions
    with open(PROCESSED_DATA_DIR / "hotpotqa_5000.json", encoding="utf-8") as f:
        all_samples = json.load(f)
    id_to_sample = {s["id"]: s for s in all_samples}

    val_questions = []
    for sid in val_ids:
        sample = id_to_sample.get(sid)
        val_questions.append(sample["question"] if sample else "")

    print(f"Val set: {len(y_val)} samples (VS={np.sum(y_val==0)}, GN={np.sum(y_val==1)})")

    # Run rule-based heuristic (self-contained to avoid spaCy model dependency)
    # Logic mirrors src/baselines.py HeuristicBaseline:
    #   - >=2 entity-like patterns + bridge dep indicators -> GRAPH
    #   - comparison keywords -> GRAPH (mapped to binary)
    #   - otherwise -> VECTOR
    import re

    COMPARISON_KW = {"same", "both", "difference", "different", "compare",
                     "whereas", "while", "between", "more", "less", "larger",
                     "smaller", "taller", "older", "younger"}
    BRIDGE_KW = {"which", "whose", "where", "who", "that"}
    ENTITY_PATTERN = re.compile(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b')  # multi-word capitalized

    def heuristic_route(q):
        q_lower = q.lower()
        entities = ENTITY_PATTERN.findall(q)
        has_bridge = any(kw in q_lower.split() for kw in BRIDGE_KW)
        has_comparison = any(kw in q_lower for kw in COMPARISON_KW)
        if len(entities) >= 2 and has_bridge:
            return 1  # GRAPH
        if has_comparison:
            return 1  # GRAPH (comparison needs both backends)
        return 0  # VECTOR

    print("Running rule-based heuristic on val set...")
    y_pred = np.array([heuristic_route(q) for q in val_questions])
    decisions = ["GRAPH" if p == 1 else "VECTOR" for p in y_pred]

    acc = accuracy_score(y_val, y_pred)
    macro_f1 = f1_score(y_val, y_pred, average="macro")
    report = classification_report(
        y_val, y_pred,
        target_names=["VECTOR_SUFFICIENT", "GRAPH_NEEDED"],
        output_dict=True,
    )

    print(f"\n{'='*60}")
    print(f"  HEURISTIC BASELINE RESULTS (val n={len(y_val)})")
    print(f"{'='*60}")
    print(f"  Accuracy:  {acc:.3f} ({acc*100:.1f}%)")
    print(f"  Macro F1:  {macro_f1:.3f}")
    print(f"  VS F1:     {report['VECTOR_SUFFICIENT']['f1-score']:.3f}")
    print(f"  GN F1:     {report['GRAPH_NEEDED']['f1-score']:.3f}")
    print(f"  VS Recall: {report['VECTOR_SUFFICIENT']['recall']:.3f}")
    print(f"  GN Recall: {report['GRAPH_NEEDED']['recall']:.3f}")

    routing_dist = {"VECTOR": 0, "GRAPH": 0}
    for d in decisions:
        routing_dist[d] = routing_dist.get(d, 0) + 1
    print(f"\n  Routing distribution: {dict(routing_dist)}")

    # Save results
    results = {
        "method": "HeuristicBaseline",
        "val_size": len(y_val),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "vs_f1": report["VECTOR_SUFFICIENT"]["f1-score"],
        "gn_f1": report["GRAPH_NEEDED"]["f1-score"],
        "vs_recall": report["VECTOR_SUFFICIENT"]["recall"],
        "gn_recall": report["GRAPH_NEEDED"]["recall"],
        "routing_distribution": routing_dist,
        "classification_report": report,
    }
    out_path = exp_dir / "heuristic_baseline_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
