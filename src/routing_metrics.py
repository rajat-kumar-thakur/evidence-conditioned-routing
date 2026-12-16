"""
Metrics for binary routers that output a score s(q) = estimated P(GRAPH_NEEDED | q).

Pure functions on numpy arrays so they can be unit-tested independently of any model.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def classify_metrics(y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    f1s = f1_score(y, pred, labels=[0, 1], average=None, zero_division=0)
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    return {
        "accuracy": float((y == pred).mean()),
        "macro_f1": float(f1s.mean()),
        "vs_f1": float(f1s[0]),
        "gn_f1": float(f1s[1]),
        "gn_recall": float(cm[1, 1] / max(cm[1].sum(), 1)),
        "graph_rate": float(pred.mean()),
        "confusion": cm.tolist(),
    }


def tune_threshold(scores: np.ndarray, y: np.ndarray, grid: Optional[Iterable[float]] = None) -> float:
    """Threshold maximising macro-F1 on (scores, y); ties go to the higher threshold (fewer graph calls)."""
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y).astype(int)
    if grid is None:
        grid = np.unique(np.concatenate([np.round(np.linspace(0, 1, 101), 2), np.unique(scores)]))
    best_t, best_f = 1.0, -1.0
    for t in sorted(set(float(g) for g in grid)):
        f = f1_score(y, (scores >= t).astype(int), average="macro", zero_division=0)
        if f >= best_f - 1e-12:
            best_t, best_f = t, f
    return float(best_t)


def budget_threshold(scores: np.ndarray, rate: float) -> float:
    """Threshold whose graph-routing rate on ``scores`` is as close as possible to ``rate`` (label-free)."""
    scores = np.asarray(scores, dtype=float)
    candidates = np.unique(scores)
    rates = np.array([(scores >= t).mean() for t in candidates])
    return float(candidates[int(np.argmin(np.abs(rates - rate)))])


def expected_calibration_error(y: np.ndarray, s: np.ndarray, bins: int = 10) -> float:
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(s, edges[1:-1], right=True), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - s[m].mean())
    return float(ece)


def reliability_curve(y: np.ndarray, s: np.ndarray, bins: int = 10) -> List[Dict[str, float]]:
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(s, edges[1:-1], right=True), 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        if m.any():
            out.append({"bin": b, "mean_score": float(s[m].mean()), "frac_positive": float(y[m].mean()),
                        "count": int(m.sum())})
    return out


def prob_metrics(y: np.ndarray, s: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    return {
        "auroc": float(roc_auc_score(y, s)),
        "auprc": float(average_precision_score(y, s)),
        "brier": float(np.mean((s - y) ** 2)),
        "ece": expected_calibration_error(y, s),
        "mean_score": float(s.mean()),
    }


def end_to_end(pred: np.ndarray, outcomes: List[Dict[str, float]], graph_backend: str = "hybrid") -> Dict[str, float]:
    """Answer quality when each query is served by vector (pred 0) or ``graph_backend`` (pred 1)."""
    pred = np.asarray(pred).astype(int)
    f1 = np.array([o["vector_f1"] if p == 0 else o[f"{graph_backend}_f1"] for p, o in zip(pred, outcomes)])
    em = np.array([o["vector_em"] if p == 0 else o[f"{graph_backend}_em"] for p, o in zip(pred, outcomes)])
    return {"f1": float(f1.mean()), "em": float(em.mean()), "per_query_f1": f1}


def oracle(outcomes: List[Dict[str, float]], backends=("vector", "graph", "hybrid")) -> Dict[str, float]:
    f1 = np.array([max(o[f"{b}_f1"] for b in backends) for o in outcomes])
    em = np.array([max(o[f"{b}_em"] for b in backends) for o in outcomes])
    return {"f1": float(f1.mean()), "em": float(em.mean()), "per_query_f1": f1}


def bootstrap_mean_diff(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 42) -> Dict[str, float]:
    """Paired bootstrap of mean(a) - mean(b): 95% percentile CI and a null-centred two-sided p-value."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    rng = np.random.RandomState(seed)
    boots = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(n)])
    obs = float(d.mean())
    p = float(np.mean(np.abs(boots - boots.mean()) >= abs(obs)))
    return {"diff": obs, "ci_low": float(np.percentile(boots, 2.5)), "ci_high": float(np.percentile(boots, 97.5)),
            "p_value": p, "n_bootstrap": n}


def bootstrap_macro_f1_diff(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n: int = 10000,
                            seed: int = 42) -> Dict[str, float]:
    """Paired bootstrap of macro-F1(a) - macro-F1(b) over questions, null-centred two-sided p-value."""
    y = np.asarray(y).astype(int)
    pred_a = np.asarray(pred_a).astype(int)
    pred_b = np.asarray(pred_b).astype(int)
    rng = np.random.RandomState(seed)

    def mf1(t, p):  # fast binary macro-F1 from confusion counts (same definition as sklearn, zero_division=0)
        tn, fp, fn, tp = np.bincount(2 * t + p, minlength=4)
        f_pos = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        f_neg = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
        return (f_pos + f_neg) / 2

    obs = mf1(y, pred_a) - mf1(y, pred_b)
    boots = np.empty(n)
    for k in range(n):
        i = rng.randint(0, len(y), len(y))
        boots[k] = mf1(y[i], pred_a[i]) - mf1(y[i], pred_b[i])
    p = float(np.mean(np.abs(boots - boots.mean()) >= abs(obs)))
    return {"diff": float(obs), "ci_low": float(np.percentile(boots, 2.5)), "ci_high": float(np.percentile(boots, 97.5)),
            "p_value": p, "n_bootstrap": n}


def holm_adjust(pvalues: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1) for a family of tests."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = {}, 0.0
    for rank, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[key] = running
    return adjusted


def format_p(p: float, n_resamples: Optional[int] = None) -> str:
    """Report a resampling p-value of 0 as an upper bound instead of 0."""
    if n_resamples and p <= 0:
        return f"< {1.0 / n_resamples:.0e}"
    return f"{p:.3g}"


def bootstrap_auc_diff(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, n: int = 2000, seed: int = 42) -> Dict[str, float]:
    """Paired bootstrap of AUROC(a) - AUROC(b) with a two-sided p-value."""
    y = np.asarray(y).astype(int)
    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], s_a[i]) - roc_auc_score(y[i], s_b[i]))
    diffs = np.array(diffs)
    obs = roc_auc_score(y, s_a) - roc_auc_score(y, s_b)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff": float(obs), "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5)),
            "p_value": float(min(p, 1.0)), "n_bootstrap": int(len(diffs))}
