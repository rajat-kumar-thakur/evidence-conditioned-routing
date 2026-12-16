"""
Utility functions for AdaptiveRAG.
"""
import time
from functools import wraps
from typing import List, Dict, Any
import re


def timer(func):
    """Decorator to measure function execution time."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = (time.time() - start) * 1000  # ms
        return result, elapsed
    return wrapper


def normalize_answer(text: str) -> str:
    """Normalize answer text for evaluation."""
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)
    # Remove articles
    text = re.sub(r'\b(a|an|the)\b', ' ', text)
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text


def compute_f1(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 score."""
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()

    if not pred_tokens or not gt_tokens:
        return float(pred_tokens == gt_tokens)

    common = set(pred_tokens) & set(gt_tokens)
    num_common = sum(min(pred_tokens.count(t), gt_tokens.count(t)) for t in common)

    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_tokens)
    recall = num_common / len(gt_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def compute_exact_match(prediction: str, ground_truth: str) -> float:
    """Compute exact match score."""
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def chunk_text(text: str, chunk_size: int = 256, overlap: int = 0) -> List[str]:
    """Split text into chunks."""
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size - overlap):
        chunk = ' '.join(words[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)

    return chunks


def format_context(documents: List[str], max_length: int = 8000) -> str:
    """Format retrieved documents into context string."""
    context = "\n\n".join(f"[{i+1}] {doc}" for i, doc in enumerate(documents))

    # Truncate if too long
    if len(context) > max_length:
        context = context[:max_length] + "..."

    return context


def resolve_max_tokens_param(model: str) -> str:
    """Return the correct max tokens parameter name for a given model."""
    if not model:
        return "max_tokens"
    model_lower = model.lower()
    if model_lower.startswith(("gpt-5", "gpt-6", "o1", "o3")):
        return "max_completion_tokens"
    return "max_tokens"


def supports_temperature(model: str) -> bool:
    """gpt-6 models only accept the default temperature (requests with temperature=0 return HTTP 400)."""
    return not (model or "").lower().startswith("gpt-6")


def apply_max_tokens_param(params: Dict[str, Any], model: str, max_tokens: int) -> Dict[str, Any]:
    """Apply the appropriate max tokens parameter to request params."""
    if max_tokens is None:
        return params
    param_name = resolve_max_tokens_param(model)
    params[param_name] = max_tokens
    return params
