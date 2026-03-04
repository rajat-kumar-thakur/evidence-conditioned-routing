"""
Data loading utilities for HotpotQA, 2WikiMultiHopQA, and MuSiQue datasets.
"""
from typing import List, Dict, Any, Optional
from pathlib import Path
import json
import urllib.request
import zipfile
import os
from datasets import load_dataset
from tqdm import tqdm

from .config import RAW_DATA_DIR, PROCESSED_DATA_DIR


# Dataset identifiers
DATASETS = {
    "hotpotqa": "hotpot_qa",
    "2wikimultihopqa": "scholarly-shadows-syndicate/2WikiMultihopQA",
    "musique": "drt/musique"
}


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
    dataset = load_dataset("hotpot_qa", "distractor", split=split)

    samples = []
    iterator = tqdm(dataset, desc="Processing samples")

    for i, item in enumerate(iterator):
        if num_samples is not None and i >= num_samples:
            break

        sample = {
            "id": item["id"],
            "question": item["question"],
            "answer": item["answer"],
            "type": item["type"],  # 'bridge' or 'comparison'
            "level": item["level"],  # 'easy', 'medium', 'hard'
            "dataset": "hotpotqa",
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
    from tqdm import tqdm
    corpus = []
    seen_titles = set()

    for sample in tqdm(samples, desc="Extracting corpus"):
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


def download_2wikimultihopqa():
    """Download 2WikiMultiHopQA from original GitHub source."""
    data_dir = RAW_DATA_DIR / "2wikimultihopqa"
    data_dir.mkdir(parents=True, exist_ok=True)

    dev_file = data_dir / "dev.json"
    train_file = data_dir / "train.json"

    # Check if files exist and are valid (not empty/corrupted)
    def is_valid_json(filepath):
        if not filepath.exists():
            return False
        try:
            size = filepath.stat().st_size
            if size < 1000:  # Too small to be valid
                return False
            # Try reading first few bytes
            with open(filepath, 'rb') as f:
                first_bytes = f.read(10)
                # Valid JSON starts with [ or {
                return first_bytes.strip().startswith((b'[', b'{'))
        except Exception:
            return False

    if is_valid_json(dev_file) and is_valid_json(train_file):
        return data_dir

    print("Downloading 2WikiMultiHopQA from GitHub...")

    # Download from Dropbox (official link from GitHub repo)
    urls = {
        "dev.json": "https://www.dropbox.com/s/npidmtadreo6df2/dev.json?dl=1",
        "train.json": "https://www.dropbox.com/s/ms2m13252h6xubs/train.json?dl=1"
    }

    for filename, url in urls.items():
        filepath = data_dir / filename
        if not is_valid_json(filepath):
            print(f"  Downloading {filename}...")
            try:
                # Delete old corrupted file if exists
                if filepath.exists():
                    filepath.unlink()

                # Download to temp file first
                tmp_path = filepath.with_suffix(".tmp")
                urllib.request.urlretrieve(url, tmp_path)
                print(f"  Downloaded {tmp_path.stat().st_size:,} bytes")

                # Check if downloaded file is a ZIP archive
                import zipfile
                if zipfile.is_zipfile(tmp_path):
                    print(f"  Extracting ZIP archive...")
                    with zipfile.ZipFile(tmp_path, 'r') as zf:
                        # Find JSON file inside the ZIP
                        json_members = [m for m in zf.namelist()
                                        if m.endswith('.json') and not m.startswith('__MACOSX')]
                        if json_members:
                            # Extract the first matching JSON
                            target = json_members[0]
                            print(f"  Extracting {target} from ZIP...")
                            with zf.open(target) as src, open(filepath, 'wb') as dst:
                                import shutil
                                shutil.copyfileobj(src, dst)
                        else:
                            # No JSON inside — maybe nested data/ dir
                            all_files = [m for m in zf.namelist() if not m.startswith('__MACOSX')]
                            print(f"  ZIP contents: {all_files[:10]}")
                            zf.extractall(data_dir, members=all_files)
                    tmp_path.unlink()
                else:
                    # Not a ZIP — rename directly
                    tmp_path.rename(filepath)

                if filepath.exists():
                    print(f"  Saved to {filepath} ({filepath.stat().st_size:,} bytes)")
                else:
                    # Check if extracted to a subdirectory
                    alt_path = data_dir / "data" / filename
                    if alt_path.exists():
                        alt_path.rename(filepath)
                        print(f"  Saved to {filepath} ({filepath.stat().st_size:,} bytes)")

            except Exception as e:
                print(f"  Failed to download {filename}: {e}")
                # Clean up temp files
                for p in [filepath.with_suffix(".tmp"), filepath]:
                    if p.exists():
                        p.unlink()
                raise RuntimeError(f"Could not download 2WikiMultiHopQA: {e}")

    return data_dir


def load_2wikimultihopqa(split: str = "validation", num_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Load 2WikiMultiHopQA dataset from original source.

    Args:
        split: Dataset split ('train', 'validation', or 'test')
        num_samples: Number of samples to load (None for all)

    Returns:
        List of samples with question, answer, and context
    """
    print(f"Loading 2WikiMultiHopQA {split} split...")

    # Map split names
    split_map = {"validation": "dev", "dev": "dev", "train": "train", "test": "dev"}
    file_split = split_map.get(split, "dev")

    # Try to download/load from original source
    data = None
    try:
        data_dir = download_2wikimultihopqa()
        json_file = data_dir / f"{file_split}.json"

        print(f"  Loading from {json_file}")

        # Try different encodings
        encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']
        for encoding in encodings:
            try:
                with open(json_file, 'r', encoding=encoding) as f:
                    data = json.load(f)
                print(f"  Success with encoding: {encoding}")
                break
            except (UnicodeDecodeError, json.JSONDecodeError) as enc_err:
                print(f"  Encoding {encoding} failed: {enc_err}")
                continue

        # If still none, try reading as binary and decode
        if data is None:
            import gzip
            try:
                # Maybe it's gzipped
                with gzip.open(json_file, 'rt', encoding='utf-8') as f:
                    data = json.load(f)
                print("  Success with gzip decompression")
            except Exception:
                pass

    except Exception as e:
        print(f"  Direct download failed: {e}")

    # Fallback: try HuggingFace if direct download failed
    if data is None:
        print("  Direct source failed. Trying HuggingFace fallback...")
        hf_sources = [
            "xanhho/2WikiMultihopQA",
            "scholarly-shadows-syndicate/2WikiMultihopQA",
        ]
        hf_split = split if split in {"train", "validation", "test"} else "validation"
        for source in hf_sources:
            try:
                print(f"  Trying HuggingFace: {source} (split={hf_split})...")
                dataset = load_dataset(source, split=hf_split, trust_remote_code=True)
                print(f"  Success with {source}")
                # Convert HuggingFace format to list of dicts
                data = [dict(item) for item in dataset]
                break
            except Exception as e:
                print(f"  HuggingFace {source} failed: {e}")
                continue

    if data is None:
        print("  All 2WikiMultiHopQA sources failed. Returning empty dataset.")
        return []

    samples = []
    iterator = tqdm(data, desc="Processing 2WikiMultiHopQA")

    for i, item in enumerate(iterator):
        if num_samples is not None and i >= num_samples:
            break

        sample = {
            "id": item.get("_id", item.get("id", f"2wiki_{i}")),
            "question": item["question"],
            "answer": item["answer"],
            "type": item.get("type", "bridge"),
            "level": "medium",  # 2Wiki doesn't have levels
            "dataset": "2wikimultihopqa",
            "context": []
        }

        # Process context - format from original JSON or HuggingFace
        if "context" in item:
            context = item["context"]
            if isinstance(context, list):
                for ctx_item in context:
                    if isinstance(ctx_item, list) and len(ctx_item) >= 2:
                        # Format: [title, [sentences]]
                        title = ctx_item[0]
                        sentences = ctx_item[1] if isinstance(ctx_item[1], list) else [ctx_item[1]]
                        sample["context"].append({
                            "title": title,
                            "sentences": sentences,
                            "text": " ".join(sentences)
                        })
                    elif isinstance(ctx_item, dict):
                        sample["context"].append({
                            "title": ctx_item.get("title", ""),
                            "sentences": ctx_item.get("sentences", []),
                            "text": " ".join(ctx_item.get("sentences", []))
                        })
            elif isinstance(context, dict):
                # HuggingFace format: {"title": [...], "sentences": [...]}
                titles = context.get("title", [])
                sents_list = context.get("sentences", [])
                for title, sentences in zip(titles, sents_list):
                    if isinstance(sentences, list):
                        sample["context"].append({
                            "title": title,
                            "sentences": sentences,
                            "text": " ".join(sentences)
                        })

        samples.append(sample)

    print(f"Loaded {len(samples)} samples from 2WikiMultiHopQA")
    return samples


def load_musique(split: str = "validation", num_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Load MuSiQue dataset from HuggingFace.

    Args:
        split: Dataset split ('train', 'validation', or 'test')
        num_samples: Number of samples to load (None for all)

    Returns:
        List of samples with question, answer, and context
    """
    print(f"Loading MuSiQue {split} split...")

    # Try multiple sources
    musique_sources = [
        "dgslibisey/MuSiQue",
        "stonybrooknlp/musique",
        "Archive-models/musique"
    ]

    dataset = None
    for source in musique_sources:
        try:
            print(f"  Trying {source}...")
            dataset = load_dataset(source, split=split)
            print(f"  Success with {source}")
            break
        except Exception as e:
            print(f"  Failed: {e}")
            continue

    if dataset is None:
        print("  All MuSiQue sources failed. Returning empty dataset.")
        return []

    samples = []
    iterator = tqdm(dataset, desc="Processing MuSiQue")

    for i, item in enumerate(iterator):
        if num_samples is not None and i >= num_samples:
            break

        sample = {
            "id": item.get("id", f"musique_{i}"),
            "question": item["question"],
            "answer": item["answer"],
            "type": "multi-hop",
            "level": "hard",  # MuSiQue is known for complex multi-hop
            "dataset": "musique",
            "context": []
        }

        # Process paragraphs
        if "paragraphs" in item:
            for para in item["paragraphs"]:
                if isinstance(para, dict):
                    sample["context"].append({
                        "title": para.get("title", ""),
                        "sentences": [para.get("paragraph_text", "")],
                        "text": para.get("paragraph_text", "")
                    })

        samples.append(sample)

    print(f"Loaded {len(samples)} samples from MuSiQue")
    return samples


def load_multi_dataset(
    datasets: List[str] = ["hotpotqa", "2wikimultihopqa", "musique"],
    samples_per_dataset: Dict[str, int] = None,
    split: str = "validation"
) -> List[Dict[str, Any]]:
    """
    Load samples from multiple datasets.

    Args:
        datasets: List of dataset names to load
        samples_per_dataset: Dict mapping dataset name to number of samples
        split: Dataset split to use

    Returns:
        Combined list of samples from all datasets
    """
    if samples_per_dataset is None:
        samples_per_dataset = {
            "hotpotqa": 5000,
            "2wikimultihopqa": 3000,
            "musique": 1600
        }

    all_samples = []

    for ds_name in datasets:
        num_samples = samples_per_dataset.get(ds_name, 1000)

        # Skip datasets with 0 requested samples
        if num_samples is not None and num_samples <= 0:
            print(f"Skipping {ds_name} (0 samples requested)")
            continue

        if ds_name == "hotpotqa":
            samples = load_hotpotqa(split=split, num_samples=num_samples)
        elif ds_name == "2wikimultihopqa":
            samples = load_2wikimultihopqa(split=split, num_samples=num_samples)
        elif ds_name == "musique":
            samples = load_musique(split=split, num_samples=num_samples)
        else:
            print(f"Unknown dataset: {ds_name}, skipping...")
            continue

        # Add dataset source to each sample
        for s in samples:
            s["dataset"] = ds_name

        all_samples.extend(samples)

    print(f"\nTotal samples loaded: {len(all_samples)}")
    return all_samples


if __name__ == "__main__":
    # Quick test - download 100 samples from each dataset
    print("Testing HotpotQA...")
    samples_hotpot = load_hotpotqa(split="validation", num_samples=100)

    print("\nTesting 2WikiMultiHopQA...")
    try:
        samples_2wiki = load_2wikimultihopqa(split="validation", num_samples=100)
    except Exception as e:
        print(f"2WikiMultiHopQA loading failed: {e}")
        samples_2wiki = []

    print("\nTesting MuSiQue...")
    try:
        samples_musique = load_musique(split="validation", num_samples=100)
    except Exception as e:
        print(f"MuSiQue loading failed: {e}")
        samples_musique = []

    # Combined
    all_samples = samples_hotpot + samples_2wiki + samples_musique
    print(f"\nTotal test samples: {len(all_samples)}")

    # Save combined sample
    if all_samples:
        save_samples(all_samples[:100], "multi_dataset_100.json")

        # Extract corpus
        corpus = get_corpus_from_samples(all_samples)
        print(f"Corpus size: {len(corpus)} documents")
