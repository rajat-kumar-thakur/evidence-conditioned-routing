"""
Analyse decision-model routers (gpt-6-luna, gemini-decision-2) against the published MLP router.

Inputs : experiments/5k_v2_decisions/raw/*.jsonl  (from scripts/decision_benchmark.py)
Outputs: experiments/5k_v2_decisions/summary.json, tables/*.tex, figures/*.pdf

Protocol
- Same 2,977/745 split as the MLP. Thresholds for decision routers are tuned on TRAIN
  (macro-F1), never on validation; the 16 few-shot example queries are excluded from tuning.
- Also reported: a label-free budget threshold matching the MLP's validation graph rate,
  and threshold-free AUROC/AUPRC.
- End-to-end F1/EM on validation uses the stored GPT-5.2 generations (hotpot5k) and the
  stored gpt-4.1-nano generations (cross-dataset sets). GRAPH_NEEDED is served by the
  Hybrid backend (as in the published cross-dataset table) unless --graph-backend graph.

Usage:
    python -m scripts.decision_analysis
    python -m scripts.decision_analysis --skip-e4      # faster, no MLP retraining
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from src.config import EXPERIMENTS_DIR, ROUTER_HIDDEN_DIMS
from src.decision_data import CROSS_DATASETS, HOTPOT5K, load_items, load_outcomes, load_split
from src.decision_prompts import PROMPT_VERSION
from src.routing_metrics import (
    bootstrap_auc_diff,
    bootstrap_macro_f1_diff,
    bootstrap_mean_diff,
    holm_adjust,
    budget_threshold,
    classify_metrics,
    end_to_end,
    oracle,
    prob_metrics,
    reliability_curve,
    tune_threshold,
)
from src.statistical_tests import mcnemars_test

OUT = EXPERIMENTS_DIR / "5k_v2_decisions"
RAW = OUT / "raw"
MLP_PATH = EXPERIMENTS_DIR / "5k_v2" / "router_binary_smote_focal.pt"
FEATURES = EXPERIMENTS_DIR / "5k_v2" / "router_training_features.npy"
CROSS_SUMMARY = EXPERIMENTS_DIR / "5k_v2" / "cross_dataset" / "cross_dataset_summary.json"
PROVIDERS = {"openai": "gpt-6-luna", "gemini": "gemini-decision-2"}
PROVIDER_LABEL = {"openai": "GPT-6 Luna", "gemini": "Gemini Decision 2"}
PRICE_PER_M = 0.10
SEEDS = [42, 123, 456, 789, 1024]

# Modelled latency constants used throughout the original paper (ms). These are the
# paper's assumed cost model, NOT measurements (the profile file is a dry run).
COST_MODEL = {"vector": 50.0, "graph": 500.0, "hybrid": 555.0, "gen": 200.0, "mlp_route": 1.0}


def _mean(*xs):
    vals = [x for x in xs if x is not None]
    return float(np.mean(vals)) if vals else None


# (router id, condition, display name, score function on the probs dict). Score = P(GRAPH_NEEDED).
ROUTERS: List[Tuple[str, str, str, Callable[[dict], Optional[float]]]] = [
    ("E1-mechanism", "query", "Zero-shot (mechanism)", lambda p: p.get("graph_needed_mechanism")),
    ("E1-bridge", "query", "Zero-shot (bridge entity)", lambda p: p.get("graph_needed_bridge")),
    ("E1-direct", "query", "Zero-shot (similarity insufficient)", lambda p: p.get("graph_needed_direct")),
    ("E1-mean", "query", "Zero-shot (mean of 3)",
     lambda p: _mean(p.get("graph_needed_mechanism"), p.get("graph_needed_bridge"), p.get("graph_needed_direct"))),
    ("E3-fewshot", "fewshot", "Few-shot (16 examples)", lambda p: p.get("graph_needed_fewshot")),
    ("E2-insufficient", "evidence", "Evidence: passages insufficient",
     lambda p: None if p.get("evidence_sufficient") is None else 1.0 - p["evidence_sufficient"]),
    ("E2-graph", "evidence", "Evidence: graph needed", lambda p: p.get("graph_needed_evidence")),
    ("E2-mean", "evidence", "Evidence: mean of 2",
     lambda p: _mean(None if p.get("evidence_sufficient") is None else 1.0 - p["evidence_sufficient"],
                     p.get("graph_needed_evidence"))),
]
ROUTER_BY_ID = {r[0]: r for r in ROUTERS}


# ----------------------------------------------------------------------------- loading
def load_raw(dataset: str, provider: str, condition: str, run: int = 0) -> Dict[str, dict]:
    path = RAW / f"{dataset}__{provider}__{condition}.jsonl"
    if not path.exists():
        return {}
    out: Dict[str, Optional[dict]] = {}
    model = PROVIDERS[provider]
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # truncated last line after an interrupted run
                continue
            if r.get("run", 0) != run or r.get("prompt_version") != PROMPT_VERSION:
                continue
            if not str(r.get("key", "")).split("|")[1:2] == [model]:  # one model per analysis
                continue
            if r.get("error") and not str(r["error"]).startswith("blocked:"):
                out.setdefault(r["query_id"], None)
                continue
            out[r["query_id"]] = r
    return {k: v for k, v in out.items() if v is not None}


def scores_for(raw: Dict[str, dict], ids: List[str], fn) -> Tuple[np.ndarray, int]:
    """Scores aligned to ids (NaN = no answer). Refused/blocked questions score 0 (route to vector)."""
    s = np.full(len(ids), np.nan)
    refused = 0
    for i, qid in enumerate(ids):
        rec = raw.get(qid)
        if rec is None:
            continue
        v = fn(rec["probs"])
        if v is None:
            refused += 1
            v = 0.0
        s[i] = float(v)
    return s, refused


def mlp_scores(ids_len: int) -> np.ndarray:
    import torch
    from src.router import AdaptiveRouter

    X = np.load(FEATURES)
    assert len(X) == ids_len
    r = AdaptiveRouter()
    r.load(str(MLP_PATH))
    dev = next(r.model.parameters()).device
    with torch.no_grad():
        return r.model.predict_proba(torch.FloatTensor(X).to(dev)).cpu().numpy()[:, 1]


# ----------------------------------------------------------------------------- main eval
def evaluate_router(s, y, train, val, val_out, budget_rate, graph_backend, tau=None) -> dict:
    tau_train = tune_threshold(s[train], y[train]) if tau is None else tau
    tau_budget = budget_threshold(s[val], budget_rate)
    res = {"tau_train": tau_train, "tau_budget": tau_budget,
           "train_auroc": prob_metrics(y[train], s[train])["auroc"] if len(set(y[train])) > 1 else None,
           "val_prob": prob_metrics(y[val], s[val]),
           "reliability": reliability_curve(y[val], s[val])}
    for name, t in (("at_tau", tau_train), ("at_budget", tau_budget)):
        pred = (s[val] >= t).astype(int)
        e2e = end_to_end(pred, val_out, graph_backend)
        res[name] = {**classify_metrics(y[val], pred), "e2e_f1": e2e["f1"], "e2e_em": e2e["em"]}
    return res


def run_main(args, split, providers) -> dict:
    ids, y = split.ids, split.y
    fewshot_path = RAW / "fewshot_examples.json"
    excluded = set()
    if fewshot_path.exists():
        ex_ids = {e["id"] for e in json.loads(fewshot_path.read_text(encoding="utf-8"))}
        excluded = {i for i, q in enumerate(ids) if q in ex_ids}
    train = np.array([i for i in split.train_idx if i not in excluded])
    val = split.val_idx
    outcomes = load_outcomes(HOTPOT5K)
    val_out = [outcomes[ids[i]] for i in val]

    mlp = mlp_scores(len(ids))
    mlp_pred = (mlp[val] >= 0.5).astype(int)
    budget_rate = float(mlp_pred.mean())
    gb = args.graph_backend

    summary = {"protocol": {"n_train_for_tau": int(len(train)), "n_val": int(len(val)),
                            "fewshot_excluded_from_tuning": len(excluded), "graph_backend": gb,
                            "budget_rate": budget_rate, "prompt_version": PROMPT_VERSION,
                            "e2e_generator": "gpt-5.2-2025-12-11 (stored generations)"}}

    # Baselines
    base = {}
    for name, pred in (("Always-Vector", np.zeros(len(val), int)), ("Always-Graph-backend", np.ones(len(val), int))):
        e2e = end_to_end(pred, val_out, gb)
        base[name] = {**classify_metrics(y[val], pred), "e2e_f1": e2e["f1"], "e2e_em": e2e["em"]}
    for b in ("graph", "hybrid"):
        e = end_to_end(np.ones(len(val), int), val_out, b)
        base[f"Always-{b.capitalize()}"] = {"e2e_f1": e["f1"], "e2e_em": e["em"]}
    base["Oracle-2way"] = {k: v for k, v in oracle(val_out, ("vector", gb)).items() if k != "per_query_f1"}
    base["Oracle-3way"] = {k: v for k, v in oracle(val_out).items() if k != "per_query_f1"}
    mlp_res = evaluate_router(mlp, y, train, val, val_out, budget_rate, gb, tau=0.5)
    base["MLP (published, tau=0.5)"] = mlp_res
    summary["baselines"] = base
    mlp_e2e = end_to_end(mlp_pred, val_out, gb)["per_query_f1"]

    routers = defaultdict(dict)
    best = defaultdict(dict)
    for prov in providers:
        for rid, cond, disp, fn in ROUTERS:
            raw = load_raw(HOTPOT5K, prov, cond)
            if not raw:
                continue
            s, refused = scores_for(raw, ids, fn)
            cov_train, cov_val = np.isfinite(s[train]).mean(), np.isfinite(s[val]).mean()
            if cov_val < 1.0 or cov_train < 1.0:
                print(f"  [skip] {prov}/{rid}: coverage train={cov_train:.3f} val={cov_val:.3f} (incomplete run)")
                continue
            res = evaluate_router(s, y, train, val, val_out, budget_rate, gb)
            res.update({"condition": cond, "display": disp, "refused_or_blocked": refused})
            pred = (s[val] >= res["tau_train"]).astype(int)
            res["vs_mlp"] = {
                "mcnemar_accuracy": mcnemars_test(pred == y[val], mlp_pred == y[val], f"{prov}:{rid}", "MLP"),
                "macro_f1_bootstrap": bootstrap_macro_f1_diff(y[val], pred, mlp_pred),
                "e2e_f1_bootstrap": bootstrap_mean_diff(end_to_end(pred, val_out, gb)["per_query_f1"], mlp_e2e),
                "auroc_bootstrap": bootstrap_auc_diff(y[val], s[val], mlp[val]),
            }
            routers[prov][rid] = res
            res["_scores"] = s  # dropped before JSON dump
        # best wording per condition, chosen on TRAIN AUROC
        for cond in ("query", "fewshot", "evidence"):
            cands = {rid: r for rid, r in routers[prov].items() if r["condition"] == cond}
            if cands:
                best[prov][cond] = max(cands, key=lambda k: cands[k]["train_auroc"] or 0)
    # Holm correction within each test over the family of reported comparisons (selected router
    # per provider and condition versus the MLP)
    family = [(p, rid) for p, bc in best.items() for rid in bc.values()]
    tests = {"mcnemar_accuracy": "p_value", "macro_f1_bootstrap": "p_value", "e2e_f1_bootstrap": "p_value",
             "auroc_bootstrap": "p_value"}
    for test, key in tests.items():
        adj = holm_adjust({f"{p}:{rid}": routers[p][rid]["vs_mlp"][test][key] for p, rid in family})
        for k, v in adj.items():
            p, rid = k.split(":")
            routers[p][rid]["vs_mlp"][test]["p_holm"] = v
            routers[p][rid]["vs_mlp"][test]["family_size"] = len(family)
    summary["routers"] = routers
    summary["best_by_train_auroc"] = best
    summary["_mlp_scores"] = mlp
    summary["_train"], summary["_val"] = train, val
    return summary


# ----------------------------------------------------------------------------- E4: decision features
def train_mlp(Xtr, ytr, Xsel, ysel, seed, epochs=50, patience=10):
    import torch
    import torch.optim as optim
    from imblearn.over_sampling import SMOTE
    from torch.utils.data import DataLoader, TensorDataset

    from src.losses import FocalLoss
    from src.router import RouterMLP

    torch.manual_seed(seed)
    np.random.seed(seed)
    Xs, ys = SMOTE(random_state=seed).fit_resample(Xtr, ytr)
    counts = np.bincount(ys, minlength=2)
    w = torch.FloatTensor(len(ys) / (2 * np.maximum(counts, 1) + 1e-6))
    model = RouterMLP(Xtr.shape[1], hidden_dims=ROUTER_HIDDEN_DIMS, num_classes=2, dropout=0.4)
    crit = FocalLoss(alpha=w, gamma=2.0)
    opt = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=patience // 2)
    loader = DataLoader(TensorDataset(torch.FloatTensor(Xs), torch.LongTensor(ys)), batch_size=32, shuffle=True,
                        drop_last=True, generator=torch.Generator().manual_seed(seed))
    Xsel_t = torch.FloatTensor(Xsel)
    best_acc, best_state, wait = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()
        model.eval()
        acc = float((model.predict(Xsel_t).numpy() == ysel).mean())
        sched.step(acc)
        if acc > best_acc:
            best_acc, best_state, wait = acc, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


E4_CACHE = OUT / "e4.json"
# display names for variants whose cached keys predate the current labels (e4.json keeps the old keys)
E4_DISPLAY = {"MLP on phi (411-d, re-trained)": "MLP on query features ($\\phi$, \\dimd{411}, re-trained)",
              "MLP on decision features (12-d)": "MLP on decision features (\\dimd{12})",
              "MLP on phi + decision (423-d)": "MLP on $\\phi$ + decision features (\\dimd{423})",
              "MLP on decision + evidence (14-d)": "MLP on decision + evidence features (\\dimd{14})",
              "MLP on phi + decision + evidence (425-d)": "MLP on $\\phi$ + decision + evidence features (\\dimd{425})"}


def run_e4(split, providers, reuse: bool = False) -> dict:
    """Train MLPs on decision-model judgements (5 seeds x 2 protocols x 5 feature sets per provider).

    Results (including per-seed metrics) are cached in e4.json; ``reuse`` loads them instead of retraining.
    """
    if reuse and E4_CACHE.exists():
        print(f"  E4: reusing {E4_CACHE}")
        return json.loads(E4_CACHE.read_text(encoding="utf-8"))
    import torch
    from sklearn.model_selection import train_test_split

    torch.set_num_threads(4)  # small model: more threads only add overhead
    ids, y = split.ids, split.y
    phi = np.load(FEATURES)
    tr, va = split.train_idx, split.val_idx
    out = {}
    for prov in providers:
        diag = load_raw(HOTPOT5K, prov, "diagnostics")
        query = load_raw(HOTPOT5K, prov, "query")
        evid = load_raw(HOTPOT5K, prov, "evidence")
        if not (len(diag) == len(query) == len(evid) == len(ids)):
            print(f"  [skip E4] {prov}: diagnostics={len(diag)} query={len(query)} evidence={len(evid)} of {len(ids)}")
            continue
        dnames = list(next(iter(diag.values()))["probs"])
        qnames = list(next(iter(query.values()))["probs"])
        enames = list(next(iter(evid.values()))["probs"])
        def mat(raw, names):
            return np.array([[raw[q]["probs"].get(n) if raw[q]["probs"].get(n) is not None else 0.0 for n in names]
                             for q in ids], dtype=np.float32)
        dec = np.hstack([mat(diag, dnames), mat(query, qnames)])
        ev = mat(evid, enames)
        variants = {
            "MLP on query features ($\\phi$, \\dimd{411}, re-trained)": phi,
            "MLP on decision features (\\dimd{12})": dec,
            "MLP on phi + decision (423-d)": np.hstack([phi, dec]),
            "MLP on decision + evidence (14-d)": np.hstack([dec, ev]),
            "MLP on phi + decision + evidence (425-d)": np.hstack([phi, dec, ev]),
        }
        res = {}
        for vname, X in variants.items():
            res[vname] = {}
            for protocol in ("val-selected (published)", "inner-split (clean)"):
                runs = []
                for seed in SEEDS:
                    if protocol.startswith("val"):
                        fit_idx, sel_idx = tr, va
                    else:
                        fit_idx, sel_idx = train_test_split(tr, test_size=0.15, random_state=seed, stratify=y[tr])
                    model = train_mlp(X[fit_idx], y[fit_idx], X[sel_idx], y[sel_idx], seed)
                    with torch.no_grad():
                        p = model.predict_proba(torch.FloatTensor(X[va])).numpy()[:, 1]
                    m = classify_metrics(y[va], (p >= 0.5).astype(int))
                    m["auroc"] = prob_metrics(y[va], p)["auroc"]
                    m.pop("confusion", None)
                    runs.append(m)
                # sample standard deviation over seeds (ddof=1)
                agg = {k: {"mean": float(np.mean([r[k] for r in runs])),
                           "std": float(np.std([r[k] for r in runs], ddof=1))}
                       for k in ("accuracy", "macro_f1", "gn_f1", "auroc", "graph_rate")}
                res[vname][protocol] = {"seeds": SEEDS, "per_seed": runs, "summary": agg}
                print(f"  E4 {prov} | {vname} | {protocol}: macroF1={agg['macro_f1']['mean']:.3f}"
                      f"±{agg['macro_f1']['std']:.3f} AUROC={agg['auroc']['mean']:.3f}", flush=True)
        out[prov] = {"decision_feature_names": dnames + qnames, "evidence_feature_names": enames, "results": res}
    E4_CACHE.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ----------------------------------------------------------------------------- cross-dataset
def run_cross(main: dict, providers, graph_backend: str) -> dict:
    published = json.loads(CROSS_SUMMARY.read_text(encoding="utf-8"))["results"] if CROSS_SUMMARY.exists() else {}
    out = {}
    for ds in CROSS_DATASETS:
        dname = f"cross_{ds}"
        items = load_items(dname)
        ids = [it["id"] for it in items]
        outs = load_outcomes(dname)
        o = [outs[i] for i in ids]
        row = {"n": len(ids)}
        row["Always-Vector"] = {**end_to_end(np.zeros(len(ids), int), o, graph_backend), "graph_rate": 0.0}
        for b in ("graph", "hybrid"):
            row[f"Always-{b.capitalize()}"] = {**end_to_end(np.ones(len(ids), int), o, b), "graph_rate": 1.0}
        row["Oracle-3way"] = oracle(o)
        pub = published.get(ds, {})
        if "AdaptiveRAG" in pub:
            row["MLP (published)"] = {"f1": pub["AdaptiveRAG"]["avg_f1"], "em": pub["AdaptiveRAG"]["avg_em"],
                                      "graph_rate": pub["AdaptiveRAG"]["routing_pcts"].get("GRAPH_NEEDED", 0) / 100}
        if "Cascade" in pub:
            row["Answer-aware cascade (uses gold answer)"] = {
                "f1": pub["Cascade"]["avg_f1"], "em": pub["Cascade"]["avg_em"],
                "graph_rate": pub["Cascade"]["routing_pcts"].get("HYBRID", 0) / 100}
        for prov in providers:
            for rid in ("E1-mechanism", "E1-bridge", "E1-direct", "E1-mean", "E2-insufficient", "E2-graph", "E2-mean"):
                r_main = main["routers"].get(prov, {}).get(rid)
                _, cond, _, fn = ROUTER_BY_ID[rid]
                raw = load_raw(dname, prov, cond)
                if r_main is None or not raw:
                    continue
                s, refused = scores_for(raw, ids, fn)
                if not np.isfinite(s).all():
                    print(f"  [skip cross] {prov}/{rid}/{ds}: incomplete ({np.isfinite(s).mean():.2f})")
                    continue
                pred = (s >= r_main["tau_train"]).astype(int)
                e = end_to_end(pred, o, graph_backend)
                row[f"{prov}:{rid}"] = {"f1": e["f1"], "em": e["em"], "graph_rate": float(pred.mean()),
                                        "tau_from_hotpot_train": r_main["tau_train"], "refused": refused}
        for k, v in row.items():
            if isinstance(v, dict):
                v.pop("per_query_f1", None)
        out[ds] = row
    return out


# ----------------------------------------------------------------------------- failure analysis
def run_failure_analysis(main: dict, split) -> dict:
    """Why the MLP router errs, and which errors the best evidence-conditioned router fixes.

    Uses the gold-answer containment flags of the retrieval cache, which are available
    offline for analysis but never to a router.
    """
    items = load_items(HOTPOT5K)
    y, val = split.y, main["_val"]
    mlp_pred = (main["_mlp_scores"][val] >= 0.5).astype(int)
    groups = {"TN": (0, 0), "FP": (0, 1), "FN": (1, 0), "TP": (1, 1)}
    out = {"by_outcome": {}, "fixed_by_evidence_router": {}}
    for g, (t, p) in groups.items():
        idx = [val[k] for k in range(len(val)) if y[val[k]] == t and mlp_pred[k] == p]
        sub = [items[i] for i in idx]
        n = len(sub)
        out["by_outcome"][g] = {
            "n": n,
            "vector_has_answer": float(np.mean([bool(s.get("vector_has_answer")) for s in sub])) if n else None,
            "graph_has_answer": float(np.mean([bool(s.get("graph_has_answer")) for s in sub])) if n else None,
            "bridge_share": float(np.mean([s.get("type") == "bridge" for s in sub])) if n else None,
            "hard_share": float(np.mean([s.get("level") == "hard" for s in sub])) if n else None,
        }
    for prov, by_cond in main["best_by_train_auroc"].items():
        rid = by_cond.get("evidence")
        if not rid:
            continue
        r = main["routers"][prov][rid]
        e2 = (r["_scores"][val] >= r["tau_train"]).astype(int)
        fixed = {}
        for g in ("FP", "FN"):
            t, p = groups[g]
            ks = [k for k in range(len(val)) if y[val[k]] == t and mlp_pred[k] == p]
            fixed[g] = {"n": len(ks), "fixed": int(sum(e2[k] == t for k in ks))}
        new_err = sum(1 for k in range(len(val)) if mlp_pred[k] == y[val[k]] and e2[k] != y[val[k]])
        fixed["new_errors_on_mlp_correct"] = int(new_err)
        out["fixed_by_evidence_router"][f"{prov}:{rid}"] = fixed
    return out


def run_type_breakdown(main: dict, split, graph_backend: str) -> dict:
    """QA F1 by HotpotQA question type and level on the validation split (no in-sample queries)."""
    items = load_items(HOTPOT5K)
    outcomes = load_outcomes(HOTPOT5K)
    y, val = split.y, main["_val"]
    routers = {"MLP": (main["_mlp_scores"][val] >= 0.5).astype(int)}
    for prov, by_cond in main["best_by_train_auroc"].items():
        for cond in ("query", "evidence"):
            rid = by_cond.get(cond)
            if rid:
                r = main["routers"][prov][rid]
                routers[f"{prov}:{rid}"] = (r["_scores"][val] >= r["tau_train"]).astype(int)
    cells = defaultdict(list)
    for k, i in enumerate(val):
        cells[(items[i]["type"], items[i]["level"])].append(k)
        cells[(items[i]["type"], "all")].append(k)
        cells[("all", "all")].append(k)
    out = {}
    for (t, lvl), ks in sorted(cells.items()):
        o = [outcomes[split.ids[val[k]]] for k in ks]
        row = {"n": len(ks),
               "vector": float(np.mean([x["vector_f1"] for x in o])),
               graph_backend: float(np.mean([x[f"{graph_backend}_f1"] for x in o])),
               "oracle": float(np.mean([max(x["vector_f1"], x[f"{graph_backend}_f1"]) for x in o]))}
        for name, pred in routers.items():
            row[name] = end_to_end(pred[ks], o, graph_backend)["f1"]
        out[f"{t}/{lvl}"] = row
    return out


# ----------------------------------------------------------------------------- stability, latency, cost
def run_stability(main: dict, split, providers) -> dict:
    out = {}
    for prov in providers:
        base = load_raw(HOTPOT5K, prov, "query", run=0)
        reps = {r: load_raw(HOTPOT5K, prov, "query", run=r) for r in (1, 2)}
        if not all(reps.values()):
            continue
        res = {}
        for rid in ("E1-mechanism", "E1-bridge", "E1-direct", "E1-mean"):
            fn = ROUTER_BY_ID[rid][3]
            tau = main["routers"].get(prov, {}).get(rid, {}).get("tau_train")
            per = {}
            for r, rep in reps.items():
                common = [q for q in rep if q in base]
                a = np.array([fn(base[q]["probs"]) or 0.0 for q in common])
                b = np.array([fn(rep[q]["probs"]) or 0.0 for q in common])
                from scipy.stats import spearmanr
                per[f"run{r}"] = {"n": len(common), "mean_abs_diff": float(np.abs(a - b).mean()),
                                  "max_abs_diff": float(np.abs(a - b).max()),
                                  "spearman": float(spearmanr(a, b).correlation),
                                  "decision_flip_rate": float(((a >= tau) != (b >= tau)).mean()) if tau is not None else None}
            res[rid] = per
        out[prov] = res
    return out


def run_latency_cost(providers) -> dict:
    out = {}
    for prov in providers:
        res = {}
        for cond in ("query", "evidence", "fewshot", "diagnostics"):
            main = load_raw(HOTPOT5K, prov, cond, run=0)
            seq = load_raw(HOTPOT5K, prov, cond, run=100)
            entry = {}
            if main:
                toks = np.array([r["input_tokens"] for r in main.values()])
                entry.update({"n_main": len(main), "mean_input_tokens": float(toks.mean()),
                              "usd_per_1k_queries": float(toks.mean() / 1e6 * PRICE_PER_M * 1000),
                              "usd_total_main_run": float(toks.sum() / 1e6 * PRICE_PER_M)})
            if seq:
                lat = np.array([r["latency_ms"] for r in seq.values() if r.get("sequential")])
                if len(lat):
                    entry.update({"n_sequential": int(len(lat)), "latency_p50": float(np.percentile(lat, 50)),
                                  "latency_p95": float(np.percentile(lat, 95)),
                                  "latency_p99": float(np.percentile(lat, 99)), "latency_mean": float(lat.mean())})
            if entry:
                res[cond] = entry
        out[prov] = res
    return out


def modelled_latency(graph_rate: float, route_ms: float, evidence_first: bool, c: dict) -> float:
    """Expected per-query latency (ms) of a sequential pipeline with per-backend stage means ``c``.

    Query-routed:    route + (1-g)(ret_v + gen_v) + g(ret_h + gen_h)
    Evidence-first:  ret_v + route + (1-g) gen_v + g(ret_g + gen_h)
    (an evidence-conditioned router always runs vector retrieval; a Graph_Needed decision adds graph
    retrieval and the generator then reads the hybrid context).
    """
    g = graph_rate
    if evidence_first:
        return c["ret_v"] + route_ms + (1 - g) * c["gen_v"] + g * (c["ret_g"] + c["gen_h"])
    return route_ms + (1 - g) * (c["ret_v"] + c["gen_v"]) + g * (c["ret_h"] + c["gen_h"])


LIVE_PROFILE = EXPERIMENTS_DIR / "5k_v2" / "latency_profile_live.json"


def measured_cost_model() -> Optional[dict]:
    """Mean stage latencies from the live sequential profile (scripts/latency_profile.py)."""
    if not LIVE_PROFILE.exists():
        return None
    prof = json.loads(LIVE_PROFILE.read_text(encoding="utf-8"))
    if prof.get("mode") != "live":
        return None
    st, rt = prof["statistics"], prof.get("routers", {})
    c = {"ret_v": st["vector_rag"]["retrieval"]["mean"], "ret_g": st["graph_rag"]["retrieval"]["mean"],
         "ret_h": st["hybrid_rag"]["retrieval"]["mean"], "gen_v": st["vector_rag"]["generation"]["mean"],
         "gen_g": st["graph_rag"]["generation"]["mean"], "gen_h": st["hybrid_rag"]["generation"]["mean"],
         "n": prof["num_queries"], "environment": prof.get("environment", {})}
    c["ratio_graph_vector"] = c["ret_g"] / c["ret_v"]
    if "mlp_features_ms" in rt and "mlp_inference_ms" in rt:
        c["mlp_route"] = rt["mlp_features_ms"]["mean"] + rt["mlp_inference_ms"]["mean"]
    for prov in PROVIDERS:
        for cond in ("query", "evidence"):
            k = f"{prov}_{cond}_ms"
            if k in rt:
                c[f"{prov}_{cond}_route"] = rt[k]["mean"]
    return c


def run_latency_models(summary: dict, graph_backend: str) -> dict:
    """Expected latency per router at its tuned threshold, from live measurements only.

    Few-shot routers were not timed and are omitted. Routing cost is the live-profile mean of the
    request as issued (all questions of the condition in one call).
    """
    c = measured_cost_model()
    if c is None:
        return {"measured_constants": None, "routers": {}}
    lat_runs = summary["latency_cost"]
    base = summary["main"]["baselines"]
    out = {"measured_constants": c, "routers": {}, "generator_for_latency": "gpt-6-luna",
           "generator_for_quality": summary["main"]["protocol"]["e2e_generator"]}
    hyb = c["ret_h"] + c["gen_h"]
    rows = {"Always-Vector": (None, None, 0.0, base["Always-Vector"]["e2e_f1"], c["ret_v"] + c["gen_v"]),
            "Always-Hybrid": (None, None, 1.0, base["Always-Hybrid"]["e2e_f1"], hyb)}
    mlp = base["MLP (published, tau=0.5)"]["at_tau"]
    if "mlp_route" in c:
        rows["MLP"] = (None, "query", mlp["graph_rate"], mlp["e2e_f1"],
                       modelled_latency(mlp["graph_rate"], c["mlp_route"], False, c))
    for prov, rs in summary["main"]["routers"].items():
        for rid, r in rs.items():
            cond = r["condition"]
            key = f"{prov}_{'evidence' if cond == 'evidence' else 'query'}_route"
            if cond == "fewshot" or key not in c:
                continue
            g = r["at_tau"]["graph_rate"]
            rows[f"{prov}:{rid}"] = (prov, cond, g, r["at_tau"]["e2e_f1"],
                                     modelled_latency(g, c[key], cond == "evidence", c))
    for name, (prov, cond, g, f1, lat) in rows.items():
        entry = {"graph_rate": g, "e2e_f1": f1, "latency_measured": float(lat),
                 "reduction_vs_always_hybrid_measured": float(1 - lat / hyb)}
        if prov is not None:
            entry["usd_per_1k_queries"] = lat_runs.get(prov, {}).get(
                "evidence" if cond == "evidence" else "query", {}).get("usd_per_1k_queries")
            entry["route_ms"] = c[f"{prov}_{'evidence' if cond == 'evidence' else 'query'}_route"]
        elif name == "MLP":
            entry["route_ms"] = c["mlp_route"]
        out["routers"][name] = entry
    # sensitivity of the saving to the graph/vector retrieval cost ratio (graph retrieval rescaled)
    sens = {}
    pick = ["MLP"] + [f"{p}:{bc[k]}" for p, bc in summary["main"]["best_by_train_auroc"].items()
                      for k in ("query", "evidence") if k in bc]
    for rho in (1, 2, 3, 5, 10, 20):
        cc = dict(c)
        cc["ret_g"] = rho * c["ret_v"]
        cc["ret_h"] = c["ret_v"] + cc["ret_g"]
        row = {}
        for name in pick:
            if name not in rows:
                continue
            prov, cond, g, _, _ = rows[name]
            route = c["mlp_route"] if prov is None else c[f"{prov}_{'evidence' if cond == 'evidence' else 'query'}_route"]
            lat = modelled_latency(g, route, cond == "evidence", cc)
            row[name] = float(1 - lat / (cc["ret_h"] + cc["gen_h"]))
        sens[str(rho)] = row
    out["sensitivity_reduction_vs_always_hybrid_by_rho"] = sens
    return out


# ----------------------------------------------------------------------------- tables
COND_LABEL = {"query": "zero-shot, question only", "fewshot": "few-shot, question only",
              "evidence": "evidence-conditioned"}
NOT_MEASURED = "n.m."
SHORT_WORDING = {"E1-mechanism": "zero-shot mechanism wording", "E1-bridge": "zero-shot bridge-entity wording",
                 "E1-direct": "zero-shot similarity wording", "E1-mean": "mean of the three zero-shot wordings",
                 "E2-insufficient": "evidence sufficiency question", "E2-graph": "evidence graph-needed question",
                 "E2-mean": "mean of the two evidence questions", "E3-fewshot": "few-shot"}
LEGEND = "``--'': not applicable; n.m.: not measured."


def _fmt(v, nd=3, pct=False):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    return f"{100 * v:.1f}" if pct else f"{v:.{nd}f}"


def latex_table(cols, rows, better, caption, label, note, oracle_rows=(), row_best_cols=(), first_col="Router") -> str:
    """rows: list of (name, {col: value}); better: {col: 'max'|'min'}; bold best non-oracle per column.

    ``row_best_cols``: additionally bold the maximum of these columns within each row.
    A row with an empty dict is a group header spanning the table.
    """
    best = {}
    for c, how in better.items():
        vals = [r[1].get(c) for r in rows if r[0] not in oracle_rows and isinstance(r[1].get(c), (int, float))]
        if vals:
            best[c] = max(vals) if how == "max" else min(vals)
    lines = ["\\begin{table*}[!tp]",  # spans both columns in the two-column layout "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             # shrink to the text width only when the table is wider than it
             "\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%",
             "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             f"{first_col} & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    for name, vals in rows:
        if name == "__midrule__":
            lines.append("\\midrule")
            continue
        if not vals:
            lines.append(f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{{name}}} \\\\")
            continue
        row_vals = [vals.get(c) for c in row_best_cols if isinstance(vals.get(c), (int, float))]
        row_max = max(row_vals) if row_vals else None
        cells = []
        for key, _, kind in cols:
            v = vals.get(key)
            s = _fmt(v, pct=(kind == "pct"), nd=(0 if kind == "ms" else 3))
            is_col_best = key in best and isinstance(v, (int, float)) and name not in oracle_rows and abs(v - best[key]) < 1e-9
            is_row_best = key in row_best_cols and row_max is not None and isinstance(v, (int, float)) and abs(v - row_max) < 1e-9
            if is_col_best or is_row_best:
                s = f"\\textbf{{{s}}}"
            cells.append(s)
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "",
              f"\\par\\smallskip\\parbox{{\\linewidth}}{{\\footnotesize\\linespread{{1}}\\selectfont {note}}}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


def write_tables(summary: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    main = summary["main"]
    base = main["baselines"]
    lat = summary.get("latency_cost", {})
    cols = [("auroc", "AUROC", "f"), ("accuracy", "Acc.", "f"), ("macro_f1", "Macro-F1", "f"),
            ("gn_f1", "GN-F1", "f"), ("graph_rate", "Hyb.\\%", "pct"), ("e2e_f1", "QA F1", "f"),
            ("e2e_em", "QA EM", "f"), ("route_ms", "Route ms", "ms")]
    better = {"auroc": "max", "accuracy": "max", "macro_f1": "max", "gn_f1": "max", "e2e_f1": "max",
              "e2e_em": "max", "route_ms": "min"}
    measured = summary.get("latency_model", {}).get("measured_constants") or {}
    mlp_route = measured.get("mlp_route", NOT_MEASURED)
    gbk = main["protocol"]["graph_backend"]
    n_live = measured.get("n", "--")
    rows = [
        ("Always-Vector", {**base["Always-Vector"], "route_ms": None}),
        (f"Always-{gbk.capitalize()}", {**base["Always-Graph-backend"], "route_ms": None}),
        ("MLP router, query features", {**base["MLP (published, tau=0.5)"]["at_tau"],
                                        "auroc": base["MLP (published, tau=0.5)"]["val_prob"]["auroc"],
                                        "route_ms": mlp_route}),
    ]
    for prov, by_cond in main["best_by_train_auroc"].items():
        rows.append(("__midrule__", {}))
        for cond in ("query", "fewshot", "evidence"):
            rid = by_cond.get(cond)
            if not rid:
                continue
            r = main["routers"][prov][rid]
            key = f"{prov}_{'evidence' if cond == 'evidence' else 'query'}_route"
            route = measured.get(key, NOT_MEASURED) if cond != "fewshot" else NOT_MEASURED
            rows.append((f"{PROVIDER_LABEL[prov]}, {COND_LABEL[cond]}",
                         {**r["at_tau"], "auroc": r["val_prob"]["auroc"], "route_ms": route}))
    rows += [("__midrule__", {}), ("Oracle", {"e2e_f1": base["Oracle-2way"]["f1"], "e2e_em": base["Oracle-2way"]["em"]})]
    chosen = "; ".join(f"{PROVIDER_LABEL[p]}: " + ", ".join(SHORT_WORDING[rid] for c, rid in bc.items() if c != "fewshot")
                       for p, bc in main["best_by_train_auroc"].items())
    note = (f"Validation split ($n{{=}}{main['protocol']['n_val']}$). Thresholds of decision-model routers are tuned "
            "on the training split only; the question wording shown for each is the one with the highest training "
            f"AUROC ({chosen}). Hyb.\\%: share of questions sent to the {gbk} backend. QA F1/EM: end-to-end answer "
            f"quality with stored {main['protocol']['e2e_generator'].split(' ')[0]} generations. Oracle: better of the "
            f"vector and {gbk} answers per question. Route ms: mean routing time per question measured live and in "
            f"sequence on {n_live} validation questions (MLP: feature extraction plus inference; decision models: one "
            "request with all questions of the condition). Bold: best router in each column except Hyb.\\%, which is not "
            "ranked (static baselines and oracle excluded). " + LEGEND)
    (out_dir / "tab_decision_main.tex").write_text(latex_table(
        cols, rows, better, "Decision-model routers versus the MLP router on the HotpotQA validation split.",
        "tab:decision_main", note, oracle_rows=("Oracle", "Always-Vector", f"Always-{gbk.capitalize()}")),
        encoding="utf-8")

    # E4
    e4 = summary.get("e4", {})
    if e4:
        cols4 = [("macro_f1", "Macro-F1", "f"), ("gn_f1", "GN-F1", "f"), ("auroc", "AUROC", "f"), ("accuracy", "Acc.", "f")]
        for protocol in ("val-selected (published)", "inner-split (clean)"):
            rows4 = []
            for prov, block in e4.items():
                rows4.append(("__midrule__", {}))
                for vname, byp in block["results"].items():
                    agg = byp[protocol]["summary"]
                    rows4.append((f"{PROVIDER_LABEL[prov]}: {E4_DISPLAY.get(vname, vname)}", {k: agg[k]["mean"] for k in agg}))
            tag = "published" if protocol.startswith("val") else "clean"
            (out_dir / f"tab_decision_features_{tag}.tex").write_text(latex_table(
                cols4, rows4[1:], {c[0]: "max" for c in cols4},
                f"Decision-model answers as router features (mean over 5 seeds, {protocol} early stopping).",
                f"tab:decision_features_{tag}",
                f"Validation split ($n{{=}}{main['protocol']['n_val']}$), threshold 0.5; mean over seeds "
                f"{', '.join(str(x) for x in SEEDS)}. Bold: best value per column. " + LEGEND),
                encoding="utf-8")

    # cost / latency
    lm = summary.get("latency_model", {})
    if lm.get("measured_constants"):
        mc = lm["measured_constants"]
        colsc = [("graph_rate", "Hyb.\\%", "pct"), ("e2e_f1", "QA F1", "f"), ("route_ms", "Route ms", "ms"),
                 ("latency_measured", "Latency ms", "ms"), ("reduction_vs_always_hybrid_measured", "Saving (\\%)", "pct"),
                 ("usd_per_1k_queries", "Router \\$/1k", "f")]
        rowsc = []
        for name in ["Always-Vector", "Always-Hybrid", "MLP"]:
            if name in lm["routers"]:
                rowsc.append(("MLP router, query features" if name == "MLP" else name, lm["routers"][name]))
        for prov, by_cond in main["best_by_train_auroc"].items():
            for cond in ("query", "evidence"):
                rid = by_cond.get(cond)
                if rid and f"{prov}:{rid}" in lm["routers"]:
                    rowsc.append((f"{PROVIDER_LABEL[prov]}, {COND_LABEL[cond]}", lm["routers"][f"{prov}:{rid}"]))
        note = (f"Expected per-question latency of a sequential pipeline built from stage means measured live, in "
                f"sequence, on {mc['n']} validation questions: retrieval {mc['ret_v']:.0f} (vector), {mc['ret_g']:.0f} "
                f"(graph) and {mc['ret_h']:.0f}\\,ms (hybrid); generation {mc['gen_v']:.0f} (vector context) and "
                f"{mc['gen_h']:.0f}\\,ms (hybrid context) with {lm.get('generator_for_latency')}. Route ms: mean routing "
                "time measured in the same run. Evidence-conditioned routers always run vector retrieval first; a "
                "Graph\\_Needed decision adds graph retrieval and hybrid-context generation. Saving: relative to "
                "Always-Hybrid. QA F1 uses stored GPT-5.2 generations. Router \\$/1k: decision-model API fee per "
                "thousand questions at the documented US\\$0.10 per million input tokens. Few-shot routers were not "
                "timed and are omitted. Bold: best router in each column except Hyb.\\%, which is not ranked (static "
                "baselines excluded). " + LEGEND)
        (out_dir / "tab_decision_cost.tex").write_text(latex_table(
            colsc, rowsc, {"e2e_f1": "max", "latency_measured": "min", "reduction_vs_always_hybrid_measured": "max",
                           "usd_per_1k_queries": "min", "route_ms": "min"},
            "Answer quality and measured cost of each routing policy on the HotpotQA validation split.",
            "tab:decision_cost", note, oracle_rows=("Always-Vector", "Always-Hybrid")), encoding="utf-8")

    # cross-dataset: compact table (selected routers) for the paper, full table for the supplement
    cross = summary.get("cross", {})
    if cross:
        ds_label = {"hotpotqa": "HotpotQA", "2wikimultihopqa": "2WikiMultiHopQA", "musique": "MuSiQue"}
        colsx = []
        for ds in cross:
            colsx += [(f"{ds}_f1", f"{ds_label.get(ds, ds)} F1", "f"), (f"{ds}_g", "Hyb.\\%", "pct")]
        static = ["Always-Vector", "Always-Graph", "Always-Hybrid", "Oracle-3way",
                  "Answer-aware cascade (uses gold answer)", "MLP (published)"]
        nice = {"Oracle-3way": "Oracle", "MLP (published)": "MLP router, query features",
                "Answer-aware cascade (uses gold answer)": "Answer-aware cascade (reads gold answer)"}

        def row_for(key):
            vals = {}
            for ds, row in cross.items():
                v = row.get(key)
                if isinstance(v, dict):
                    vals[f"{ds}_f1"] = v.get("f1")
                    vals[f"{ds}_g"] = v.get("graph_rate")
            return vals

        reference = ("Always-Vector", "Always-Graph", "Always-Hybrid", "Oracle",
                     "Answer-aware cascade (reads gold answer)")
        note_base = ("Thresholds tuned on the HotpotQA training split and applied unchanged. QA F1 uses stored "
                     "gpt-4.1-nano generations; Graph\\_Needed questions are served by the hybrid backend; Hyb.\\%: "
                     "share of questions sent to it. Oracle: best of the vector, graph and hybrid answers per question. "
                     "The answer-aware cascade checks whether the gold answer appears in the vector passages and is not "
                     "deployable. Bold: best router in each F1 column; Hyb.\\% is not ranked (static baselines, oracle and "
                     "cascade excluded). ")
        compact = [(nice.get(k, k), row_for(k)) for k in static]
        compact.append(("__midrule__", {}))
        for prov, by_cond in main["best_by_train_auroc"].items():
            for cond in ("query", "evidence"):
                rid = by_cond.get(cond)
                if rid:
                    compact.append((f"{PROVIDER_LABEL[prov]}, {COND_LABEL[cond]}", row_for(f"{prov}:{rid}")))
        (out_dir / "tab_decision_cross.tex").write_text(latex_table(
            colsx, compact, {c[0]: "max" for c in colsx if c[0].endswith("_f1")},
            "Cross-dataset generalisation ($n{=}200$ questions per dataset).", "tab:decision_cross",
            note_base + "Decision routers use the wording selected on HotpotQA training data; every wording is "
            "listed in Table~\\Sref{tab:s12}. " + LEGEND, oracle_rows=reference), encoding="utf-8")
        full = [(nice.get(k, k), row_for(k)) for k in static]
        full.append(("__midrule__", {}))
        for prov in PROVIDERS:
            for rid, cond, disp, _ in ROUTERS:
                if f"{prov}:{rid}" in next(iter(cross.values())):
                    full.append((f"{PROVIDER_LABEL[prov]}: {disp}", row_for(f"{prov}:{rid}")))
        (out_dir / "tab_s12_cross_full.tex").write_text(latex_table(
            colsx, full, {c[0]: "max" for c in colsx if c[0].endswith("_f1")},
            "Cross-dataset generalisation for every question wording ($n{=}200$ per dataset).", "tab:s12",
            note_base + LEGEND, oracle_rows=reference), encoding="utf-8")


# ----------------------------------------------------------------------------- figures
def write_figures(summary: dict, split, out_dir: Path, graph_backend: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    main = summary["main"]
    y, val = split.y, main["_val"]
    mlp = main["_mlp_scores"]
    val_out = [load_outcomes(HOTPOT5K)[split.ids[i]] for i in val]
    styles = {"query": "-", "fewshot": ":", "evidence": "--"}
    colors = {"openai": "#0072B2", "gemini": "#D55E00"}  # Okabe-Ito, colour-blind safe
    short_prov = {"openai": "Luna", "gemini": "Gemini"}
    short_cond = {"query": "question only", "fewshot": "few-shot", "evidence": "evidence"}
    plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 8, "legend.fontsize": 6.8})

    min_bin = 15  # reliability bins with fewer questions are not drawn (too noisy)

    def rel_points(scores):
        rc = [p for p in reliability_curve(y[val], scores) if p["count"] >= min_bin]
        return [p["mean_score"] for p in rc], [p["frac_positive"] for p in rc]

    # Reliability (question-only and evidence-conditioned routers; few-shot omitted for legibility)
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.plot([0, 1], [0, 1], color="0.7", lw=1)
    xs, ys = rel_points(mlp[val])
    ax.plot(xs, ys, "k-o", ms=3, label="MLP router")
    for prov, by_cond in main["best_by_train_auroc"].items():
        for cond in ("query", "evidence"):
            rid = by_cond.get(cond)
            if rid:
                xs, ys = rel_points(main["routers"][prov][rid]["_scores"][val])
                ax.plot(xs, ys, styles[cond], color=colors[prov], marker="o", ms=3,
                        label=f"{short_prov[prov]}, {short_cond[cond]}")
    ax.set_xlabel("Mean predicted P(graph needed)")
    ax.set_ylabel("Observed fraction Graph_Needed")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_decision_reliability.pdf")
    plt.close(fig)

    # Quality vs hybrid usage (threshold sweeps, tuned operating points marked)
    fig, ax = plt.subplots(figsize=(3.4, 3.6))

    def sweep(s):
        pts = []
        for t in np.unique(np.concatenate([np.linspace(0, 1, 81), np.quantile(s[val], np.linspace(0, 1, 81))])):
            pred = (s[val] >= t).astype(int)
            pts.append((pred.mean(), end_to_end(pred, val_out, graph_backend)["f1"]))
        pts.sort()
        return np.array(pts)

    def point(s, tau):
        pred = (s[val] >= tau).astype(int)
        return 100 * pred.mean(), end_to_end(pred, val_out, graph_backend)["f1"]

    p = sweep(mlp)
    ax.plot(100 * p[:, 0], p[:, 1], "k-", lw=1.2, label="MLP router")
    ax.plot(*point(mlp, 0.5), "ko", ms=5)
    for prov, by_cond in main["best_by_train_auroc"].items():
        for cond, rid in by_cond.items():
            r = main["routers"][prov][rid]
            p = sweep(r["_scores"])
            ax.plot(100 * p[:, 0], p[:, 1], styles[cond], color=colors[prov], lw=1.1,
                    label=f"{short_prov[prov]}, {short_cond[cond]}")
            ax.plot(*point(r["_scores"], r["tau_train"]), "o", color=colors[prov], ms=5,
                    markerfacecolor="white" if cond != "evidence" else colors[prov])
    base = main["baselines"]
    ax.axhline(base["Oracle-2way"]["f1"], color="0.5", ls="-.", lw=0.8, label="Oracle")
    ax.set_xlabel("Questions sent to the hybrid backend (%)")
    ax.set_ylabel("Answer F1 (validation)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    # legend below the axes so it never covers a curve
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_decision_tradeoff.pdf", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def _strip_private(o):
    if isinstance(o, dict):
        return {k: _strip_private(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, list):
        return [_strip_private(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Graph_Needed questions are served by the hybrid backend (the binary label merges GRAPH and HYBRID).
    ap.add_argument("--graph-backend", default="hybrid", choices=["hybrid"])
    ap.add_argument("--skip-e4", action="store_true")
    ap.add_argument("--reuse-e4", action="store_true", help="load E4 results from e4.json instead of retraining")
    ap.add_argument("--out-dir", type=Path, default=OUT, help="where summary.json, tables/ and figures/ go")
    ap.add_argument("--tables-only", action="store_true", help="rebuild tables from an existing summary.json")
    ap.add_argument("--figures-only", action="store_true", help="recompute main results and rebuild figures only")
    args = ap.parse_args()
    out_dir = args.out_dir
    if args.tables_only:
        write_tables(json.loads((out_dir / "summary.json").read_text(encoding="utf-8")), out_dir / "tables")
        print(f"Rebuilt tables in {out_dir / 'tables'}")
        return
    if args.figures_only:
        split = load_split()
        providers = [p for p in PROVIDERS if any(RAW.glob(f"{HOTPOT5K}__{p}__*.jsonl"))]
        write_figures({"main": run_main(args, split, providers)}, split, out_dir / "figures", args.graph_backend)
        print(f"Rebuilt figures in {out_dir / 'figures'}")
        return

    split = load_split()
    providers = [p for p in PROVIDERS if any(RAW.glob(f"{HOTPOT5K}__{p}__*.jsonl"))]
    print(f"Providers with data: {providers}")
    summary = {"main": run_main(args, split, providers)}
    summary["latency_cost"] = run_latency_cost(providers)
    summary["stability"] = run_stability(summary["main"], split, providers)
    summary["cross"] = run_cross(summary["main"], providers, args.graph_backend)
    summary["failures"] = run_failure_analysis(summary["main"], split)
    summary["type_breakdown"] = run_type_breakdown(summary["main"], split, args.graph_backend)
    if not args.skip_e4:
        summary["e4"] = run_e4(split, providers, reuse=args.reuse_e4)
    summary["latency_model"] = run_latency_models(summary, args.graph_backend)

    write_tables(summary, out_dir / "tables")
    write_figures(summary, split, out_dir / "figures", args.graph_backend)
    (out_dir / "summary.json").write_text(json.dumps(_strip_private(summary), indent=2), encoding="utf-8")
    print(f"Wrote {out_dir / 'summary.json'}, tables/ and figures/")


if __name__ == "__main__":
    main()
