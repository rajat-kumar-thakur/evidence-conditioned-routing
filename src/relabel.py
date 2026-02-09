"""
Relabel existing training data with updated labeling logic.
"""
import json
from pathlib import Path
from .config import PROCESSED_DATA_DIR
from .generate_labels import determine_label, LABEL_VECTOR, LABEL_GRAPH, LABEL_HYBRID, LABEL_UNSURE, LABEL_NAMES


def relabel_data(input_file: str = "training_labels.json", output_file: str = "training_labels_v2.json"):
    """Relabel existing data with new threshold."""
    input_path = PROCESSED_DATA_DIR / input_file
    output_path = PROCESSED_DATA_DIR / output_file

    print(f"Loading {input_path}")
    with open(input_path, 'r') as f:
        samples = json.load(f)

    print(f"Relabeling {len(samples)} samples...")

    # Track changes
    old_counts = {LABEL_VECTOR: 0, LABEL_GRAPH: 0, LABEL_HYBRID: 0, LABEL_UNSURE: 0}
    new_counts = {LABEL_VECTOR: 0, LABEL_GRAPH: 0, LABEL_HYBRID: 0, LABEL_UNSURE: 0}
    changes = 0

    for sample in samples:
        old_label = sample.get("label", LABEL_UNSURE)
        old_counts[old_label] += 1

        # Relabel with new logic
        hybrid_f1 = sample.get("hybrid_f1", 0.0)
        new_label = determine_label(sample["vector_f1"], sample["graph_f1"], hybrid_f1)
        new_counts[new_label] += 1

        if new_label != old_label:
            changes += 1

        sample["label"] = new_label
        sample["label_name"] = LABEL_NAMES.get(new_label, "UNSURE")

    # Save
    with open(output_path, 'w') as f:
        json.dump(samples, f, indent=2)

    print(f"\nRelabeling complete!")
    print(f"Changes: {changes} samples relabeled")
    print(f"\nOld distribution:")
    print(f"  VECTOR: {old_counts[LABEL_VECTOR]} ({100*old_counts[LABEL_VECTOR]/len(samples):.1f}%)")
    print(f"  GRAPH:  {old_counts[LABEL_GRAPH]} ({100*old_counts[LABEL_GRAPH]/len(samples):.1f}%)")
    print(f"  HYBRID: {old_counts[LABEL_HYBRID]} ({100*old_counts[LABEL_HYBRID]/len(samples):.1f}%)")
    print(f"  UNSURE: {old_counts[LABEL_UNSURE]} ({100*old_counts[LABEL_UNSURE]/len(samples):.1f}%)")
    print(f"\nNew distribution:")
    print(f"  VECTOR: {new_counts[LABEL_VECTOR]} ({100*new_counts[LABEL_VECTOR]/len(samples):.1f}%)")
    print(f"  GRAPH:  {new_counts[LABEL_GRAPH]} ({100*new_counts[LABEL_GRAPH]/len(samples):.1f}%)")
    print(f"  HYBRID: {new_counts[LABEL_HYBRID]} ({100*new_counts[LABEL_HYBRID]/len(samples):.1f}%)")
    print(f"  UNSURE: {new_counts[LABEL_UNSURE]} ({100*new_counts[LABEL_UNSURE]/len(samples):.1f}%)")
    print(f"\nSaved to: {output_path}")

    return samples


if __name__ == "__main__":
    relabel_data()
