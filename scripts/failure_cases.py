#!/usr/bin/env python
"""
Extract failure cases (false negatives and false positives) from the AdaptiveRAG router.

Identifies misclassified validation samples, enriches them with query metadata
from hotpotqa_5000.json, and outputs:
  1. experiments/5k_v2/failure_cases.json  -- full details for all FN/FP
  2. experiments/5k_v2/failure_cases.tex   -- LaTeX table with representative examples

Usage:
    python -m scripts.failure_cases
    python -m scripts.failure_cases --exp-dir 5k_v2 --num-examples 8
"""
import argparse
import json
import sys
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import EXPERIMENTS_DIR, PROCESSED_DATA_DIR

# ---------------------------------------------------------------------------
# Router architecture (must match training exactly)
# ---------------------------------------------------------------------------

BINARY_LABEL_NAMES = ["VECTOR_SUFFICIENT", "GRAPH_NEEDED"]


class RouterMLP(nn.Module):
    def __init__(self, input_dim=411, hidden_dims=[64, 32], num_classes=2, dropout=0.4):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_model(model_path: str, device: torch.device) -> RouterMLP:
    """Load a saved RouterMLP checkpoint."""
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = RouterMLP(
        input_dim=checkpoint["input_dim"],
        hidden_dims=checkpoint["hidden_dims"],
        num_classes=checkpoint["num_classes"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"Loaded model from {model_path}")
    print(f"  input_dim={checkpoint['input_dim']}, "
          f"hidden_dims={checkpoint['hidden_dims']}, "
          f"num_classes={checkpoint['num_classes']}")
    return model


def build_id_to_sample_map(data_path: str) -> dict:
    """Build a lookup dict from sample ID to its metadata in hotpotqa_5000.json."""
    with open(data_path, "r", encoding="utf-8") as f:
        samples = json.load(f)
    return {s["id"]: s for s in samples}


def truncate(text: str, max_len: int = 80) -> str:
    """Truncate text for display, adding ellipsis if needed."""
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def escape_latex(text: str) -> str:
    """Escape special LaTeX characters in a string."""
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for old, new in replacements:
        text = text.replace(old, new)
    return text


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------

def extract_failure_cases(
    exp_dir: str = "5k_v2",
    model_name: str = "router_binary_smote_focal.pt",
    data_path: str = None,
    num_examples: int = 8,
    seed: int = 42,
):
    """
    Run inference on the validation set, identify FN and FP cases, and
    enrich them with metadata from the original dataset.
    """
    base = EXPERIMENTS_DIR / exp_dir

    # --- Paths ----------------------------------------------------------
    model_path = base / model_name
    features_path = base / "router_training_features.npy"
    # Try binary labels first, fall back to training labels
    if (base / "router_binary_labels.npy").exists():
        labels_path = base / "router_binary_labels.npy"
    else:
        labels_path = base / "router_training_labels.npy"
    ids_path = base / "router_training_ids.json"
    if data_path is None:
        data_path = str(PROCESSED_DATA_DIR / "hotpotqa_5000.json")

    # --- Load everything ------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(str(model_path), device)

    X = np.load(str(features_path))
    y = np.load(str(labels_path))
    with open(str(ids_path), "r", encoding="utf-8") as f:
        sample_ids = json.load(f)

    # Collapse 3-class labels to binary if needed (0=VECTOR, 1+2=GRAPH_NEEDED)
    unique_labels = set(np.unique(y).tolist())
    if unique_labels - {0, 1}:
        print(f"Collapsing {len(unique_labels)}-class labels to binary (0 vs 1+)")
        y = (y > 0).astype(int)

    print(f"Features shape: {X.shape}, Labels shape: {y.shape}, IDs: {len(sample_ids)}")
    assert len(sample_ids) == len(y), (
        f"ID count ({len(sample_ids)}) != label count ({len(y)})"
    )

    id_to_sample = build_id_to_sample_map(data_path)
    print(f"Loaded {len(id_to_sample)} samples from {data_path}")

    # --- Reproduce the exact train/val split ----------------------------
    # The training code uses:
    #   X_train, X_val, y_train, y_val = train_test_split(
    #       X, y, test_size=0.2, random_state=42, stratify=y)
    # We need the *indices* so we can map back to sample IDs.
    indices = np.arange(len(y))
    idx_train, idx_val = train_test_split(
        indices, test_size=0.2, random_state=seed, stratify=y
    )

    X_val = X[idx_val]
    y_val = y[idx_val]
    val_ids = [sample_ids[i] for i in idx_val]

    print(f"Validation set: {len(idx_val)} samples")
    val_counts = np.bincount(y_val, minlength=2)
    print(f"  VECTOR_SUFFICIENT (0): {val_counts[0]}")
    print(f"  GRAPH_NEEDED     (1): {val_counts[1]}")

    # --- Run inference --------------------------------------------------
    X_tensor = torch.FloatTensor(X_val).to(device)
    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()

    preds = np.argmax(probs, axis=1)

    # Sanity-check confusion matrix against known values
    from sklearn.metrics import confusion_matrix, classification_report

    cm = confusion_matrix(y_val, preds)
    print(f"\nReproduced confusion matrix:\n{cm}")
    print(classification_report(
        y_val, preds, target_names=BINARY_LABEL_NAMES, zero_division=0
    ))

    # --- Identify misclassifications -----------------------------------
    # Label 0 = VECTOR_SUFFICIENT, Label 1 = GRAPH_NEEDED
    # FP: actual=VECTOR_SUFFICIENT (0), predicted=GRAPH_NEEDED (1)
    # FN: actual=GRAPH_NEEDED (1), predicted=VECTOR_SUFFICIENT (0)

    fp_mask = (y_val == 0) & (preds == 1)
    fn_mask = (y_val == 1) & (preds == 0)

    print(f"\nFalse Positives (actual=VECTOR, predicted=GRAPH): {fp_mask.sum()}")
    print(f"False Negatives (actual=GRAPH, predicted=VECTOR):  {fn_mask.sum()}")

    def build_case_records(mask, error_type):
        """Build enriched records for each misclassified sample."""
        records = []
        for i in np.where(mask)[0]:
            sid = val_ids[i]
            sample = id_to_sample.get(sid, {})
            conf_graph = float(probs[i, 1])
            conf_vector = float(probs[i, 0])

            records.append({
                "id": sid,
                "error_type": error_type,
                "actual_label": BINARY_LABEL_NAMES[int(y_val[i])],
                "predicted_label": BINARY_LABEL_NAMES[int(preds[i])],
                "confidence_vector": round(conf_vector, 4),
                "confidence_graph": round(conf_graph, 4),
                "question": sample.get("question", ""),
                "answer": sample.get("answer", ""),
                "type": sample.get("type", ""),
                "level": sample.get("level", ""),
            })
        # Sort by confidence of the *wrong* class (descending) to surface
        # the most confidently-wrong predictions first.
        if error_type == "FP":
            records.sort(key=lambda r: r["confidence_graph"], reverse=True)
        else:  # FN
            records.sort(key=lambda r: r["confidence_vector"], reverse=True)
        return records

    fp_records = build_case_records(fp_mask, "FP")
    fn_records = build_case_records(fn_mask, "FN")

    all_records = fp_records + fn_records

    # --- Save full failure cases ----------------------------------------
    output_path = base / "failure_cases.json"
    output = {
        "description": "Router misclassifications on the validation set",
        "model": model_name,
        "val_size": len(idx_val),
        "confusion_matrix": cm.tolist(),
        "total_fp": len(fp_records),
        "total_fn": len(fn_records),
        "false_positives": fp_records,
        "false_negatives": fn_records,
    }
    with open(str(output_path), "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(all_records)} failure cases to {output_path}")

    # --- Select representative examples ---------------------------------
    num_fn_examples = num_examples // 2
    num_fp_examples = num_examples - num_fn_examples

    def select_diverse(records, n):
        """
        Pick n records spread across confidence levels:
        highest-confidence wrong, lowest-confidence wrong, and middle.
        """
        if len(records) <= n:
            return records
        # Always include the most and least confident mistakes
        selected_indices = {0, len(records) - 1}
        # Fill remaining slots evenly across the sorted list
        remaining = n - len(selected_indices)
        if remaining > 0:
            step = max(1, (len(records) - 1) / (remaining + 1))
            for k in range(1, remaining + 1):
                idx = int(round(k * step))
                idx = min(idx, len(records) - 1)
                selected_indices.add(idx)
        # If still short (due to rounding collisions), pad from the middle
        mid = len(records) // 2
        offset = 0
        while len(selected_indices) < n:
            candidate = mid + offset
            if 0 <= candidate < len(records):
                selected_indices.add(candidate)
            candidate = mid - offset
            if 0 <= candidate < len(records):
                selected_indices.add(candidate)
            offset += 1
        indices_sorted = sorted(selected_indices)[:n]
        return [records[i] for i in indices_sorted]

    selected_fn = select_diverse(fn_records, num_fn_examples)
    selected_fp = select_diverse(fp_records, num_fp_examples)
    selected = selected_fn + selected_fp

    print(f"\nSelected {len(selected)} representative examples "
          f"({len(selected_fn)} FN, {len(selected_fp)} FP)")

    # --- Print summary --------------------------------------------------
    print(f"\n{'='*90}")
    print(f"  REPRESENTATIVE FAILURE CASES")
    print(f"{'='*90}")
    for i, rec in enumerate(selected, 1):
        tag = rec["error_type"]
        conf = rec["confidence_graph"] if tag == "FP" else rec["confidence_vector"]
        print(f"\n  [{i}] {tag} | conf={conf:.4f} | type={rec['type']} | level={rec['level']}")
        print(f"      Q: {truncate(rec['question'], 100)}")
        print(f"      A: {truncate(rec['answer'], 60)}")

    # --- Generate LaTeX table -------------------------------------------
    latex = generate_latex_table(selected)
    tex_path = base / "failure_cases.tex"
    with open(str(tex_path), "w", encoding="utf-8") as f:
        f.write(latex)
    print(f"\nSaved LaTeX table to {tex_path}")

    return output


def generate_latex_table(selected_cases: list) -> str:
    """
    Generate a LaTeX table of representative failure cases suitable for
    inclusion in a journal paper.
    """
    lines = []
    lines.append(r"\begin{table*}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Representative router misclassifications. "
                 r"FP = false positive (predicted \textsc{Graph\_Needed} but "
                 r"vector retrieval sufficed); FN = false negative (predicted "
                 r"\textsc{Vector\_Sufficient} but graph retrieval was needed). "
                 r"Confidence is the softmax probability assigned to the "
                 r"\emph{predicted} (incorrect) class.}")
    lines.append(r"\label{tab:failure-cases}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{clp{6.5cm}llr}")
    lines.append(r"\toprule")
    lines.append(r"\# & Type & Question & Q-Type & Level & Conf. \\")
    lines.append(r"\midrule")

    for i, rec in enumerate(selected_cases, 1):
        tag = rec["error_type"]
        q_text = escape_latex(truncate(rec["question"], 75))
        q_type = rec["type"].capitalize() if rec["type"] else "--"
        level = rec["level"].capitalize() if rec["level"] else "--"
        # Confidence of the *predicted* (wrong) class
        if tag == "FP":
            conf = rec["confidence_graph"]
        else:
            conf = rec["confidence_vector"]

        lines.append(
            f"  {i} & {tag} & {q_text} & {q_type} & {level} & {conf:.3f} \\\\"
        )

        # Add a midrule between FN and FP blocks if they are grouped
        if i < len(selected_cases):
            next_tag = selected_cases[i]["error_type"]
            if next_tag != tag:
                lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract failure cases from the AdaptiveRAG router."
    )
    parser.add_argument(
        "--exp-dir", default="5k_v2",
        help="Experiment directory under experiments/ (default: 5k_v2)",
    )
    parser.add_argument(
        "--model", default="router_binary_smote_focal.pt",
        help="Model checkpoint filename (default: router_binary_smote_focal.pt)",
    )
    parser.add_argument(
        "--data", default=None,
        help="Path to hotpotqa_5000.json (default: data/processed/hotpotqa_5000.json)",
    )
    parser.add_argument(
        "--num-examples", type=int, default=8,
        help="Number of representative examples for the LaTeX table (default: 8)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed used during training for the train/val split (default: 42)",
    )
    args = parser.parse_args()

    extract_failure_cases(
        exp_dir=args.exp_dir,
        model_name=args.model,
        data_path=args.data,
        num_examples=args.num_examples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
