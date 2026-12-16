"""
Manuscript figure: routing quality grouped by the information each router observes.

Every router shown is evaluated on the same 745 validation questions. Single models get a 95%
bootstrap interval (2,000 resamples of questions); the decision-feature MLPs show the mean and
standard deviation over five training seeds. Runs evaluated on other splits (three-class labels,
15k data, GPT-5.2 labels) are excluded here and reported in the supplementary table.

Usage: python -m scripts.paper_figures
Writes: experiments/5k_v2_decisions/figures/fig_information_ladder.pdf (+ .json with the plotted values)
"""
from __future__ import annotations

import json

import joblib
import numpy as np

from scripts.decision_analysis import OUT, PROVIDER_LABEL, ROUTER_BY_ID, load_raw, mlp_scores, scores_for
from src.config import EXPERIMENTS_DIR
from src.decision_data import HOTPOT5K, load_split

OKABE = {"black": "#000000", "blue": "#0072B2", "vermillion": "#D55E00", "green": "#009E73", "grey": "#7F7F7F"}


def macro_f1(t: np.ndarray, p: np.ndarray) -> float:
    tn, fp, fn, tp = np.bincount(2 * t + p, minlength=4)
    f_pos = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f_neg = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
    return (f_pos + f_neg) / 2


def boot_ci(y: np.ndarray, pred: np.ndarray, n: int = 2000, seed: int = 42):
    rng = np.random.RandomState(seed)
    vals = [macro_f1(y[i], pred[i]) for i in (rng.randint(0, len(y), len(y)) for _ in range(n))]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def torch_predict(pt_path, X):
    import torch
    from src.router import AdaptiveRouter
    r = AdaptiveRouter()
    r.load(str(pt_path))
    dev = next(r.model.parameters()).device
    with torch.no_grad():
        return r.model.predict_proba(torch.FloatTensor(X).to(dev)).cpu().numpy()[:, 1]


def main() -> None:
    s = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    split = load_split()
    y, va, ids = split.y, split.val_idx, split.ids
    yv = y[va].astype(int)
    rows = []  # (group, label, value, low, high, colour, kind)

    def single(group, label, pred, colour):
        lo, hi = boot_ci(yv, pred.astype(int))
        rows.append((group, label, macro_f1(yv, pred.astype(int)), lo, hi, colour, "boot"))

    def seeds(group, label, e4_block, variant, colour):
        per = [r["macro_f1"] for r in e4_block["results"][variant]["inner-split (clean)"]["per_seed"]]
        m, sd = float(np.mean(per)), float(np.std(per, ddof=1))
        rows.append((group, label, m, m - sd, m + sd, colour, "seeds"))

    q, r_ = "Question only", "After first-stage retrieval"
    X = np.load(EXPERIMENTS_DIR / "5k_v2" / "router_training_features.npy")
    for name, label in (("LogisticRegression", "Logistic regression"), ("GradientBoosting", "Gradient boosting")):
        m = joblib.load(EXPERIMENTS_DIR / "5k_v2_binary_sklearn" / f"model_{name}.joblib")
        single(q, label, m["classifier"].predict(m["scaler"].transform(X[va])), OKABE["grey"])
    single(q, "MLP router (published)", (mlp_scores(len(ids))[va] >= 0.5), OKABE["black"])
    Xc = np.load(EXPERIMENTS_DIR / "5k_v2_contrastive" / "router_training_features.npy")
    single(q, "MLP, fine-tuned encoder",
           torch_predict(EXPERIMENTS_DIR / "5k_v2_contrastive" / "router_model.pt", Xc[va]) >= 0.5, OKABE["black"])
    best = s["main"]["best_by_train_auroc"]
    colour = {"openai": OKABE["blue"], "gemini": OKABE["vermillion"]}
    short = {"openai": "GPT-6 Luna", "gemini": "Gemini Dec. 2"}

    def decision_pred(prov, rid):
        cond = ROUTER_BY_ID[rid][1]
        sc, _ = scores_for(load_raw(HOTPOT5K, prov, cond), ids, ROUTER_BY_ID[rid][3])
        return sc[va] >= s["main"]["routers"][prov][rid]["tau_train"]

    for prov in best:
        single(q, f"{short[prov]}, zero-shot", decision_pred(prov, best[prov]["query"]), colour[prov])
        single(q, f"{short[prov]}, few-shot", decision_pred(prov, best[prov]["fewshot"]), colour[prov])
    for prov in best:
        seeds(q, f"MLP + {short[prov]} judgements", s["e4"][prov], "MLP on phi + decision (423-d)", colour[prov])
    Xa = np.load(EXPERIMENTS_DIR / "5k_v2_augmented" / "router_training_features.npy")
    single(r_, "MLP + retrieval statistics",
           torch_predict(EXPERIMENTS_DIR / "5k_v2_augmented" / "router_binary_smote_focal.pt", Xa[va]) >= 0.5,
           OKABE["green"])
    for prov in best:
        single(r_, f"{short[prov]}, evidence", decision_pred(prov, best[prov]["evidence"]), colour[prov])
    for prov in best:
        seeds(r_, f"MLP + {short[prov]} incl. evidence", s["e4"][prov], "MLP on decision + evidence (14-d)",
              colour[prov])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 8, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(3.5, 4.1))
    ypos, labels, yy = [], [], 0.0
    group_bounds = {}
    for g in (q, r_):
        start = yy
        for row in [x for x in rows if x[0] == g]:
            ypos.append(yy)
            labels.append(row[1])
            yy -= 1
        group_bounds[g] = (start, yy + 1)
        yy -= 0.9
    for (group, label, v, lo, hi, col, kind), y0 in zip(rows, ypos):
        ax.errorbar(v, y0, xerr=[[v - lo], [hi - v]], fmt="D" if kind == "seeds" else "o", color=col,
                    ms=4 if kind == "seeds" else 4.5, capsize=2, lw=1, mfc="white" if kind == "seeds" else col)
    mlp_v = next(x[2] for x in rows if x[1] == "MLP router (published)")
    ax.axvline(mlp_v, color="0.55", ls="--", lw=0.8, zorder=0)
    import matplotlib.transforms as mtransforms
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for g, (a, b) in group_bounds.items():  # group headers in the label column, clear of the data
        ax.text(-0.03, a + 0.85, g, fontsize=7.5, fontweight="bold", ha="right", va="center", transform=trans)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    ax.set_xlim(0.40, 0.80)
    ax.set_ylim(min(ypos) - 0.8, max(ypos) + 1.4)
    ax.set_xlabel("Routing macro-F1 (validation, $n=745$)")
    ax.grid(axis="x", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    out = OUT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_information_ladder.pdf", bbox_inches="tight")
    plt.close(fig)
    (out / "fig_information_ladder.json").write_text(json.dumps(
        [{"group": g, "label": lab, "macro_f1": v, "low": lo, "high": hi, "interval": kind}
         for g, lab, v, lo, hi, _, kind in rows], indent=2), encoding="utf-8")
    for g, lab, v, lo, hi, _, kind in rows:
        print(f"{g[:8]:8s} {lab:38s} {v:.3f} [{lo:.3f}, {hi:.3f}] ({kind})")


if __name__ == "__main__":
    main()
