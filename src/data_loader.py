"""
Data loading utilities for HotpotQA and other datasets.
"""
from typing import List, Dict, Any, Optional
from pathlib import Path
import json
from datasets import load_dataset
from tqdm import tqdm

from .config import RAW_DATA_DIR, PROCESSED_DATA_DIR


def load_hotpotqa(split: str = "validation", num_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Load HotpotQA dataset from HuggingFace.

    Args:
        split: Dataset split ('train' or 'validation')
        num_samples: Number of samples to load (None for all)

    Returns:
        List of samples with question, answer, and supporting facts
    """
    print(f"Loading HotpotQA {split} split...")
    dataset = load_dataset("hotpot_qa", "distractor", split=split, trust_remote_code=True)

    samples = []
    iterator = tqdm(dataset, desc="Processing samples")

    for i, item in enumerate(iterator):
        if num_samples and i >= num_samples:
            break

        sample = {
            "id": item["id"],
            "question": item["question"],
            "answer": item["answer"],
            "type": item["type"],  # 'bridge' or 'comparison'
            "level": item["level"],  # 'easy', 'medium', 'hard'
            "supporting_facts": {
                "titles": item["supporting_facts"]["title"],
                "sent_ids": item["supporting_facts"]["sent_id"]
            },
            "context": []
        }

        # Process context paragraphs
        for title, sentences in zip(item["context"]["title"], item["context"]["sentences"]):
            sample["context"].append({
                "title": title,
                "sentences": sentences,
                "text": " ".join(sentences)
            })

        samples.append(sample)

    print(f"Loaded {len(samples)} samples")
    return samples


def get_corpus_from_samples(samples: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """
    Extract corpus documents from HotpotQA samples.

    Returns:
        List of documents with 'title', 'text', and 'doc_id'
    """
    corpus = []
    seen_titles = set()

    for sample in samples:
        for ctx in sample["context"]:
            if ctx["title"] not in seen_titles:
                corpus.append({
                    "doc_id": f"doc_{len(corpus)}",
                    "title": ctx["title"],
                    "text": ctx["text"]
                })
                seen_titles.add(ctx["title"])

    return corpus


def save_samples(samples: List[Dict[str, Any]], filename: str):
    """Save samples to JSON file."""
    filepath = PROCESSED_DATA_DIR / filename
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(samples)} samples to {filepath}")


def load_samples(filename: str) -> List[Dict[str, Any]]:
    """Load samples from JSON file."""
    filepath = PROCESSED_DATA_DIR / filename

    with open(filepath, 'r', encoding='utf-8') as f:
        samples = json.load(f)

    print(f"Loaded {len(samples)} samples from {filepath}")
    return samples


if __name__ == "__main__":
    # Quick test - download 100 samples
    samples = load_hotpotqa(split="validation", num_samples=100)
    save_samples(samples, "hotpotqa_100.json")

    # Extract corpus
    corpus = get_corpus_from_samples(samples)
    print(f"Corpus size: {len(corpus)} documents")
