#!/usr/bin/env python
"""
Partition HotpotQA evaluation results by query type (bridge/comparison)
and difficulty level (easy/medium/hard), then compute per-partition
F1/EM for each method: Vector RAG, Graph RAG, Hybrid, AdaptiveRAG, Oracle.

This script is offline -- it uses cached label-generation results
(vector_answer, graph_answer, hybrid_answer, vector_f1, graph_f1, etc.)
and the trained router model to compute per-type statistics without
re-running any RAG pipeline or LLM calls.

Usage:
    python -m scripts.query_type_eval --exp-dir 5k_v2
    python -m scripts.query_type_eval --exp-dir 5k_v2 --labels labels_5k_gpt52.json
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import EXPERIMENTS_DIR, PROCESSED_DATA_DIR
from src.utils import compute_f1, compute_exact_match

import torch.nn as nn


class RouterMLP(nn.Module):
    """MLP router (local copy to avoid heavy transitive imports from src.router)."""
    def __init__(self, input_dim=411, hidden_dims=None, num_classes=2, dropout=0.4):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 32]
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
# Data loading
# ---------------------------------------------------------------------------

def load_hotpotqa_samples(data_file: str) -> List[Dict[str, Any]]:
    """Load HotpotQA samples from data/processed/."""
    filepath = PROCESSED_DATA_DIR / data_file
    with open(filepath, "r", encoding="utf-8") as f:
        samples = json.load(f)
    print(f"Loaded {len(samples)} samples from {filepath}")
    return samples


def load_label_results(label_file: str) -> List[Dict[str, Any]]:
    """Load per-sample label-generation results that contain vector/graph/hybrid answers and F1s."""
    filepath = PROCESSED_DATA_DIR / label_file
    with open(filepath, "r", encoding="utf-8") as f:
        labels = json.load(f)
    print(f"Loaded {len(labels)} label results from {filepath}")
    return labels


def load_router_model(exp_dir: Path) -> Tuple[torch.nn.Module, torch.device, int]:
    """Load the binary router model (SMOTE+Focal variant preferred)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Preference order for router checkpoint
    candidates = [
        "router_binary_smote_focal.pt",
        "router_binary_smote.pt",
        "router_binary_focal.pt",
        "router_binary.pt",
    ]
    model_path = None
    for name in candidates:
        p = exp_dir / name
        if p.exists():
            model_path = p
            break

    if model_path is None:
        raise FileNotFoundError(
            f"No binary router checkpoint found in {exp_dir}. "
            f"Looked for: {candidates}"
        )

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = RouterMLP(
        input_dim=checkpoint["input_dim"],
        hidden_dims=checkpoint["hidden_dims"],
        num_classes=checkpoint["num_classes"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    n_classes = checkpoint["num_classes"]
    print(f"Loaded router from {model_path} (input_dim={checkpoint['input_dim']}, "
          f"classes={n_classes})")
    return model, device, n_classes


def load_training_artifacts(exp_dir: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load features, binary labels, and sample IDs produced during training."""
    features = np.load(exp_dir / "router_training_features.npy")
    labels = np.load(exp_dir / "router_training_labels.npy")
    with open(exp_dir / "router_training_ids.json", "r", encoding="utf-8") as f:
        ids = json.load(f)
    print(f"Loaded training artifacts: features {features.shape}, "
          f"labels {labels.shape}, ids {len(ids)}")
    return features, labels, ids


# ---------------------------------------------------------------------------
# Partition helpers
# ---------------------------------------------------------------------------

def build_label_lookup(label_results: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Index label-generation results by sample ID."""
    return {item["id"]: item for item in label_results}


def partition_samples(
    samples: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Partition samples into groups by (type, level) and also overall
    type-only and level-only groups.

    Returns dict keyed by partition name -> list of samples.
    """
    partitions: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for s in samples:
        qtype = s.get("type", "unknown")
        level = s.get("level", "unknown")

        partitions[f"{qtype}/{level}"].append(s)
        partitions[f"type:{qtype}"].append(s)
        partitions[f"level:{level}"].append(s)

    partitions["all"] = list(samples)
    return dict(partitions)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def compute_partition_scores(
    partition_samples: List[Dict[str, Any]],
    label_lookup: Dict[str, Dict[str, Any]],
    router_predictions: Dict[str, int],
) -> Dict[str, Dict[str, float]]:
    """
    For a single partition, compute F1/EM for each method.

    Methods:
        - Vector RAG:   always use vector_answer
        - Graph RAG:    always use graph_answer
        - Hybrid:       always use hybrid_answer
        - AdaptiveRAG:  use router prediction to pick vector or graph answer
        - Oracle:       pick the answer with higher F1 (vector or graph)

    Returns dict: method_name -> {f1, em, count}.
    """
    methods = {
        "Vector RAG": {"f1s": [], "ems": []},
        "Graph RAG": {"f1s": [], "ems": []},
        "Hybrid": {"f1s": [], "ems": []},
        "AdaptiveRAG": {"f1s": [], "ems": []},
        "Oracle": {"f1s": [], "ems": []},
    }

    matched = 0

    for sample in partition_samples:
        sid = sample["id"]
        lbl = label_lookup.get(sid)
        if lbl is None:
            # Sample not in label results; skip
            continue

        gold = sample["answer"]

        # Pre-computed answers from label generation
        vec_ans = lbl.get("vector_answer", "")
        graph_ans = lbl.get("graph_answer", "")
        hybrid_ans = lbl.get("hybrid_answer", "")

        # Vector RAG
        vec_f1 = compute_f1(vec_ans, gold) if vec_ans else 0.0
        vec_em = compute_exact_match(vec_ans, gold) if vec_ans else 0.0
        methods["Vector RAG"]["f1s"].append(vec_f1)
        methods["Vector RAG"]["ems"].append(vec_em)

        # Graph RAG
        graph_f1 = compute_f1(graph_ans, gold) if graph_ans else 0.0
        graph_em = compute_exact_match(graph_ans, gold) if graph_ans else 0.0
        methods["Graph RAG"]["f1s"].append(graph_f1)
        methods["Graph RAG"]["ems"].append(graph_em)

        # Hybrid
        hybrid_f1 = compute_f1(hybrid_ans, gold) if hybrid_ans else 0.0
        hybrid_em = compute_exact_match(hybrid_ans, gold) if hybrid_ans else 0.0
        methods["Hybrid"]["f1s"].append(hybrid_f1)
        methods["Hybrid"]["ems"].append(hybrid_em)

        # AdaptiveRAG (binary router: 0=VECTOR_SUFFICIENT, 1=GRAPH_NEEDED)
        pred = router_predictions.get(sid)
        if pred is not None:
            adaptive_ans = graph_ans if pred == 1 else vec_ans
        else:
            # Fallback to vector if no prediction available
            adaptive_ans = vec_ans
        adaptive_f1 = compute_f1(adaptive_ans, gold) if adaptive_ans else 0.0
        adaptive_em = compute_exact_match(adaptive_ans, gold) if adaptive_ans else 0.0
        methods["AdaptiveRAG"]["f1s"].append(adaptive_f1)
        methods["AdaptiveRAG"]["ems"].append(adaptive_em)

        # Oracle: pick the answer (vector or graph) with better F1
        if graph_f1 > vec_f1:
            oracle_f1, oracle_em = graph_f1, graph_em
        else:
            oracle_f1, oracle_em = vec_f1, vec_em
        methods["Oracle"]["f1s"].append(oracle_f1)
        methods["Oracle"]["ems"].append(oracle_em)

        matched += 1

    results = {}
    for method, scores in methods.items():
        n = len(scores["f1s"])
        results[method] = {
            "f1": round(np.mean(scores["f1s"]), 4) if n else 0.0,
            "em": round(np.mean(scores["ems"]), 4) if n else 0.0,
            "count": n,
        }

    return results


def get_router_predictions(
    model: torch.nn.Module,
    device: torch.device,
    features: np.ndarray,
    ids: List[str],
) -> Dict[str, int]:
    """Run the router model on all training features and return id -> prediction."""
    model.eval()
    X = torch.tensor(features, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits = model(X)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
    return {sid: int(p) for sid, p in zip(ids, preds)}


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def build_results_json(
    partition_scores: Dict[str, Dict[str, Dict[str, float]]],
) -> Dict[str, Any]:
    """Structure results into a clean JSON-serialisable dict."""
    return {
        "description": "Per-partition F1/EM scores for each method on HotpotQA",
        "partitions": partition_scores,
    }


def generate_latex_table(
    partition_scores: Dict[str, Dict[str, Dict[str, float]]],
) -> str:
    """
    Generate a LaTeX table with rows = partitions, columns = methods.
    Shows F1 / EM for each cell.
    """
    methods = ["Vector RAG", "Graph RAG", "Hybrid", "AdaptiveRAG", "Oracle"]

    # Select which partitions to show and in what order
    display_order = []

    # Overall first
    if "all" in partition_scores:
        display_order.append(("All", "all"))

    # By type
    for t in ["bridge", "comparison"]:
        key = f"type:{t}"
        if key in partition_scores:
            display_order.append((t.capitalize(), key))

    # By level
    for lv in ["easy", "medium", "hard"]:
        key = f"level:{lv}"
        if key in partition_scores:
            display_order.append((lv.capitalize(), key))

    # Type x level combinations
    for t in ["bridge", "comparison"]:
        for lv in ["easy", "medium", "hard"]:
            key = f"{t}/{lv}"
            if key in partition_scores:
                display_order.append((f"{t.capitalize()}/{lv.capitalize()}", key))

    n_methods = len(methods)
    col_spec = "l" + "cc" * n_methods

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Per-partition F1/EM on HotpotQA by query type and difficulty level.}")
    lines.append(r"\label{tab:query_type_results}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")

    # Header row 1: method names spanning two columns each
    header1 = r"\textbf{Partition}"
    for m in methods:
        header1 += r" & \multicolumn{2}{c}{\textbf{" + m + "}}"
    header1 += r" \\"
    lines.append(header1)

    # Header row 2: F1 / EM sub-columns
    header2_parts = [""]
    for _ in methods:
        header2_parts.append(r"\textbf{F1}")
        header2_parts.append(r"\textbf{EM}")
    lines.append(" & ".join(header2_parts) + r" \\")
    lines.append(r"\midrule")

    # Data rows
    for display_name, key in display_order:
        scores = partition_scores[key]
        n = scores[methods[0]]["count"]
        row_label = f"{display_name} (n={n})"
        cells = [row_label]

        # Find best F1 and best EM in this row for bolding
        f1_vals = {m: scores[m]["f1"] for m in methods}
        em_vals = {m: scores[m]["em"] for m in methods}
        best_f1 = max(f1_vals.values())
        best_em = max(em_vals.values())

        for m in methods:
            f1_val = scores[m]["f1"]
            em_val = scores[m]["em"]

            f1_str = f"{f1_val:.4f}"
            em_str = f"{em_val:.4f}"

            if f1_val == best_f1:
                f1_str = r"\textbf{" + f1_str + "}"
            if em_val == best_em:
                em_str = r"\textbf{" + em_str + "}"

            cells.append(f1_str)
            cells.append(em_str)

        lines.append(" & ".join(cells) + r" \\")

        # Add midrule after the "All" row and after type-only and level-only groups
        if key == "all":
            lines.append(r"\midrule")
        elif key == "type:comparison":
            lines.append(r"\midrule")
        elif key == "level:hard":
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def print_summary(partition_scores: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    """Print a readable summary to stdout."""
    methods = ["Vector RAG", "Graph RAG", "Hybrid", "AdaptiveRAG", "Oracle"]

    print("\n" + "=" * 90)
    print("  Query-Type Evaluation Results")
    print("=" * 90)

    header = f"{'Partition':<25s}"
    for m in methods:
        header += f" | {m:>14s}"
    print(header)
    print("-" * 90)

    sorted_keys = sorted(partition_scores.keys())
    # Show 'all' first
    if "all" in sorted_keys:
        sorted_keys.remove("all")
        sorted_keys.insert(0, "all")

    for key in sorted_keys:
        scores = partition_scores[key]
        n = scores[methods[0]]["count"]
        label = f"{key} (n={n})"
        row = f"{label:<25s}"
        for m in methods:
            f1 = scores[m]["f1"]
            em = scores[m]["em"]
            row += f" | {f1:.3f}/{em:.3f}"
        print(row)

    print("=" * 90)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def find_label_file(exp_dir_name: str) -> str:
    """Find the best available label results file for this experiment."""
    candidates = [
        f"labels_{exp_dir_name}.json",
        f"labels_{exp_dir_name}_gpt52.json",
        "labels_5k_gpt52.json",
        f"training_labels_{exp_dir_name}.json",
        "training_labels.json",
    ]
    for name in candidates:
        if (PROCESSED_DATA_DIR / name).exists():
            return name
    raise FileNotFoundError(
        f"No label results file found in {PROCESSED_DATA_DIR}. "
        f"Looked for: {candidates}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Partition HotpotQA results by query type/level and compute per-type F1/EM."
    )
    parser.add_argument(
        "--exp-dir", type=str, default="5k_v2",
        help="Experiment directory name under experiments/ (default: 5k_v2)",
    )
    parser.add_argument(
        "--data", type=str, default="hotpotqa_5000.json",
        help="HotpotQA data file in data/processed/ (default: hotpotqa_5000.json)",
    )
    parser.add_argument(
        "--labels", type=str, default=None,
        help="Label results JSON file in data/processed/ (auto-detected if omitted)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output JSON path (default: experiments/<exp-dir>/query_type_results.json)",
    )
    args = parser.parse_args()

    exp_dir = EXPERIMENTS_DIR / args.exp_dir

    # 1. Load HotpotQA samples (contains type/level metadata)
    print("\n--- Loading HotpotQA samples ---")
    samples = load_hotpotqa_samples(args.data)

    # 2. Load label-generation results (contains per-sample vector/graph/hybrid answers)
    print("\n--- Loading label results ---")
    label_file = args.labels if args.labels else find_label_file(args.exp_dir)
    label_results = load_label_results(label_file)
    label_lookup = build_label_lookup(label_results)

    # 3. Load router model and training artifacts
    print("\n--- Loading router model ---")
    model, device, n_classes = load_router_model(exp_dir)

    print("\n--- Loading training artifacts ---")
    features, labels, ids = load_training_artifacts(exp_dir)

    # 4. Run router predictions on all samples with features
    print("\n--- Computing router predictions ---")
    router_predictions = get_router_predictions(model, device, features, ids)
    pred_counts = defaultdict(int)
    for p in router_predictions.values():
        pred_counts[p] += 1
    print(f"Router predictions: {dict(pred_counts)}")

    # 5. Filter to only HotpotQA samples that exist in label results
    matched_samples = [s for s in samples if s["id"] in label_lookup]
    print(f"\nMatched {len(matched_samples)} / {len(samples)} samples with label results")

    # 6. Partition and score
    print("\n--- Partitioning and scoring ---")
    partitions = partition_samples(matched_samples)

    partition_scores = {}
    for pname, psamples in sorted(partitions.items()):
        scores = compute_partition_scores(
            psamples, label_lookup, router_predictions
        )
        partition_scores[pname] = scores

    # 7. Print summary
    print_summary(partition_scores)

    # 8. Save JSON results
    output_path = Path(args.output) if args.output else exp_dir / "query_type_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results_json = build_results_json(partition_scores)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results_json, f, indent=2, ensure_ascii=False)
    print(f"\nJSON results saved to {output_path}")

    # 9. Generate and save LaTeX table
    latex = generate_latex_table(partition_scores)
    latex_path = output_path.with_suffix(".tex")
    with open(latex_path, "w", encoding="utf-8") as f:
        f.write(latex)
    print(f"LaTeX table saved to {latex_path}")


if __name__ == "__main__":
    main()
