"""
Extra LaTeX tables for the KBS manuscript, generated from stored results (no hand-typed numbers).

Reads experiments/5k_v2_decisions/summary.json and the comparison files of earlier runs, and
writes into experiments/5k_v2_decisions/tables/:
  tab_ceiling.tex          main paper: every attempt at query-only routing vs evidence-conditioned
  tab_failures.tex         main paper: why the MLP router errs, and what evidence fixes
  tab_s1_wordings.tex      supplement: every question wording, both providers
  tab_s6_types.tex         supplement: answer F1 by question type and level (validation split)
  tab_s10_stability.tex    supplement: determinism, cost and latency sensitivity

Usage: python -m scripts.decision_tables_extra
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts.decision_analysis import COND_LABEL, LEGEND, OUT, PROVIDER_LABEL, ROUTER_BY_ID, latex_table
from src.config import EXPERIMENTS_DIR


def _best(run: str, method: str | None = None, multiclass: bool = False) -> dict:
    """Validation metrics of a stored run (best-ranked or named method). Binary runs must report GN-F1."""
    rows = json.loads((EXPERIMENTS_DIR / run / "comparison.json").read_text(encoding="utf-8"))["ranked_methods"]
    r = next(x for x in rows if x["method"] == method) if method else rows[0]
    if not multiclass and "grp_nd_f1" not in r:
        raise ValueError(f"{run}/{r['method']} has no binary Graph_Needed F1 (three-class result?)")
    return {"accuracy": r["val_acc"], "macro_f1": r["val_macro_f1"], "gn_f1": None if multiclass else r["grp_nd_f1"]}


def _binary_sklearn(name: str) -> dict:
    r = json.loads((EXPERIMENTS_DIR / "5k_v2_binary_sklearn" / f"results_{name}.json").read_text(encoding="utf-8"))
    return {"accuracy": r["val_accuracy"], "macro_f1": r["val_macro_f1"], "gn_f1": r["val_per_class"]["GRAPH_NEEDED"]["f1"]}


def _val_size(run: str, three_class: bool = False) -> int:
    import numpy as np
    from sklearn.model_selection import train_test_split
    d = EXPERIMENTS_DIR / run
    y = np.load(d / ("router_training_labels.npy" if three_class else "router_binary_labels.npy")
                if (d / "router_binary_labels.npy").exists() or three_class else d / "router_training_labels.npy")
    _, va = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
    return len(va)


def _three_class_overlap() -> int:
    """How many of the three-class validation questions are also in the binary validation split."""
    import numpy as np
    from sklearn.model_selection import train_test_split
    d = EXPERIMENTS_DIR / "5k_v2"
    y3, yb = np.load(d / "router_training_labels.npy"), np.load(d / "router_binary_labels.npy")
    idx = np.arange(len(yb))
    _, v3 = train_test_split(idx, test_size=0.2, random_state=42, stratify=y3)
    _, vb = train_test_split(idx, test_size=0.2, random_state=42, stratify=yb)
    return len(set(v3) & set(vb))


def ceiling_table(s: dict) -> str:
    main = s["main"]
    e4 = s.get("e4", {})
    heur = json.loads((EXPERIMENTS_DIR / "5k_v2" / "heuristic_baseline_results.json").read_text(encoding="utf-8"))
    rows = [("\\emph{Question only}", {})]
    rows.append(("MLP, \\dimd{411} query features (published checkpoint)",
                 {**main["baselines"]["MLP (published, tau=0.5)"]["at_tau"], "info": "$q$"}))
    if e4:
        prov0 = next(iter(e4))
        agg = e4[prov0]["results"]["MLP on phi (411-d, re-trained)"]["inner-split (clean)"]["summary"]
        rows.append(("MLP, \\dimd{411}, mean of 5 seeds (clean early stopping)",
                     {"macro_f1": agg["macro_f1"]["mean"], "gn_f1": agg["gn_f1"]["mean"],
                      "accuracy": agg["accuracy"]["mean"], "info": "$q$"}))
    rows.append(("Three-class labels (V/G/H), MLP$^{b}$", {**_best("5k_v2", "MLP (SMOTE+Focal)", multiclass=True), "info": "$q$"}))
    rows.append(("Logistic regression, \\dimd{411}", {**_binary_sklearn("LogisticRegression"), "info": "$q$"}))
    rows.append(("Gradient boosting, \\dimd{411}", {**_binary_sklearn("GradientBoosting"), "info": "$q$"}))
    rows.append(("Rule-based heuristic", {"accuracy": heur["accuracy"], "macro_f1": heur["macro_f1"],
                                          "gn_f1": heur["gn_f1"], "info": "$q$"}))
    rows.append(("MLP, 15k training questions$^{a}$", {**_best("15k"), "info": "$q$"}))
    rows.append(("MLP, labels from GPT-5.2 (\\dimd{399})$^{a}$", {**_best("5k_gpt52"), "info": "$q$"}))
    rows.append(("MLP, contrastively fine-tuned encoder (semi-hard)", {**_best("5k_v2_contrastive"), "info": "$q$"}))
    for prov, by_cond in main["best_by_train_auroc"].items():
        for cond in ("query", "fewshot"):
            rid = by_cond.get(cond)
            if rid:
                rows.append((f"{PROVIDER_LABEL[prov]}, {COND_LABEL[cond]}", {**main["routers"][prov][rid]["at_tau"], "info": "$q$"}))
    for prov, blk in e4.items():
        agg = blk["results"]["MLP on phi + decision (423-d)"]["inner-split (clean)"]["summary"]
        rows.append((f"MLP, query features + {PROVIDER_LABEL[prov]} judgements",
                     {"macro_f1": agg["macro_f1"]["mean"], "gn_f1": agg["gn_f1"]["mean"],
                      "accuracy": agg["accuracy"]["mean"], "info": "$q$"}))
    rows.append(("\\emph{After first-stage retrieval}", {}))
    rows.append(("MLP, query features + 10 retrieval probes (\\dimd{421})", {**_best("5k_v2_augmented"), "info": "$q,\\,$stats of $R(q)$"}))
    for prov, by_cond in main["best_by_train_auroc"].items():
        rid = by_cond.get("evidence")
        if rid:
            rows.append((f"{PROVIDER_LABEL[prov]}, {COND_LABEL['evidence']}",
                         {**main["routers"][prov][rid]["at_tau"], "info": "$q,\\,R_v(q)$"}))
    for prov, blk in e4.items():
        agg = blk["results"]["MLP on decision + evidence (14-d)"]["inner-split (clean)"]["summary"]
        rows.append((f"MLP, 14 {PROVIDER_LABEL[prov]} judgements incl.\\ evidence",
                     {"macro_f1": agg["macro_f1"]["mean"], "gn_f1": agg["gn_f1"]["mean"],
                      "accuracy": agg["accuracy"]["mean"], "info": "$q,\\,R_v(q)$"}))
    # section headers as midrule-separated labels without values
    out_rows = []
    for name, vals in rows:
        if name.startswith("\\emph"):
            if out_rows:
                out_rows.append(("__midrule__", {}))
            out_rows.append((name, {}))
        else:
            out_rows.append((name, vals))
    cols = [("info", "Observes", "s"), ("accuracy", "Acc.", "f"), ("macro_f1", "Macro-F1", "f"), ("gn_f1", "GN-F1", "f")]
    return latex_table(cols, out_rows, {"accuracy": "max", "macro_f1": "max", "gn_f1": "max"},
                       "Routing quality by what the router observes (HotpotQA validation split, $n{=}745$).",
                       "tab:ceiling",
                       "Rows are grouped by the information the router uses; $q$: the question, $R_v(q)$: the passages "
                       "returned by vector retrieval. Thresholds: 0.5 for MLPs and classifiers, tuned on the training "
                       "split for decision models. Earlier runs are reported from their stored results. "
                       f"$^{{a}}$Evaluated on the validation split of that run ($n{{=}}{_val_size('15k')}$ and "
                       f"$n{{=}}{_val_size('5k_gpt52')}$). $^{{b}}$Three-class macro-F1 on a split stratified on the "
                       f"three-class label, sharing {_three_class_overlap()} of its {_val_size('5k_v2', True)} validation "
                       "questions with the main split; not comparable cell by cell and excluded from bolding. All other "
                       "rows use the same 745 questions. Bold: best value per column. " + LEGEND,
                       oracle_rows=("Three-class labels (V/G/H), MLP$^{b}$",))


def failures_table(s: dict) -> str:
    f = s["failures"]
    names = {"TN": "Correct, vector", "FP": "False positive", "FN": "False negative", "TP": "Correct, hybrid"}
    rows = []
    for g in ("TN", "FP", "FN", "TP"):
        b = f["by_outcome"][g]
        row = {"n": float(b["n"]), "vec": b["vector_has_answer"], "graph": b["graph_has_answer"], "bridge": b["bridge_share"]}
        for key, fx in f["fixed_by_evidence_router"].items():
            prov = key.split(":")[0]
            row[f"fix_{prov}"] = (f"{fx[g]['fixed']}/{fx[g]['n']}" if g in ("FP", "FN") else "--")
        rows.append((names[g], row))
    cols = [("n", "$n$", "ms"), ("vec", "Ans.\\ in $R_v$ (\\%)", "pct"), ("graph", "Ans.\\ in $R_g$ (\\%)", "pct"),
            ("bridge", "Bridge (\\%)", "pct")]
    for key in f["fixed_by_evidence_router"]:
        prov = key.split(":")[0]
        cols.append((f"fix_{prov}", f"Fixed ({PROVIDER_LABEL[prov].split()[0]})", "s"))
    new = "; ".join(f"{PROVIDER_LABEL[k.split(':')[0]]}: {v['new_errors_on_mlp_correct']}"
                    for k, v in f["fixed_by_evidence_router"].items())
    return latex_table(cols, rows, {},
                       "Outcomes of the MLP router on the validation split and what the evidence-conditioned routers change.",
                       "tab:failures",
                       "Ans.\\ in $R_v$ / $R_g$: share of questions whose vector / graph passages contain the gold answer "
                       "string (an offline diagnostic, never shown to any router). Fixed by: errors of the MLP that the "
                       f"evidence-conditioned router routes correctly. New errors introduced on questions the MLP routed "
                       f"correctly: {new}. No bold: descriptive table. " + LEGEND, first_col="MLP outcome")


def wordings_table(s: dict) -> str:
    rows = []
    for prov, rs in s["main"]["routers"].items():
        rows.append(("__midrule__", {}))
        for rid in ("E1-mechanism", "E1-bridge", "E1-direct", "E1-mean", "E3-fewshot", "E2-insufficient", "E2-graph", "E2-mean"):
            r = rs.get(rid)
            if r:
                rows.append((f"{PROVIDER_LABEL[prov]}: {ROUTER_BY_ID[rid][2]}",
                             {"train_auroc": r["train_auroc"], "auroc": r["val_prob"]["auroc"], "tau": r["tau_train"],
                              "macro_f1": r["at_tau"]["macro_f1"], "graph_rate": r["at_tau"]["graph_rate"],
                              "budget_macro_f1": r["at_budget"]["macro_f1"], "ece": r["val_prob"]["ece"]}))
    cols = [("train_auroc", "Train AUROC", "f"), ("auroc", "Val.\\ AUROC", "f"), ("tau", "$\\tau$", "f"),
            ("macro_f1", "Macro-F1", "f"), ("graph_rate", "Hyb.\\%", "pct"), ("budget_macro_f1", f"Macro-F1 @{100 * s['main']['protocol']['budget_rate']:.1f}\\%", "f"),
            ("ece", "ECE", "f")]
    return latex_table(cols, rows[1:], {"train_auroc": "max", "auroc": "max", "macro_f1": "max",
                                        "budget_macro_f1": "max", "ece": "min"},
                       "Every question wording of the decision-model routers.", "tab:s1",
                       f"Validation split ($n{{=}}{s['main']['protocol']['n_val']}$); $\\tau$ tuned on the training split. Macro-F1 @{100 * s['main']['protocol']['budget_rate']:.1f}\\%: at the "
                       "label-free threshold that routes as many questions to the hybrid backend as the MLP. ECE: expected "
                       "calibration error with respect to the routing label. Bold: best value per column. " + LEGEND)


def types_table(s: dict) -> str:
    tb = s["type_breakdown"]
    order = ["bridge/easy", "bridge/medium", "bridge/hard", "bridge/all", "comparison/easy", "comparison/medium",
             "comparison/hard", "comparison/all", "all/all"]
    router_keys = [k for k in tb["all/all"] if ":" in k]
    rows = []
    for key in order:
        if key in tb:
            v = tb[key]
            label = "All" if key == "all/all" else key.replace("/", ", ").replace("comparison", "Comparison").replace("bridge", "Bridge")
            rows.append((f"{label} ($n{{=}}{v['n']}$)", {k: v[k] for k in v if k != "n"}))
    cols = [("vector", "Vector", "f"), ("hybrid", "Hybrid", "f"), ("MLP", "MLP", "f")]
    for k in router_keys:
        prov, rid = k.split(":")
        cols.append((k, f"{PROVIDER_LABEL[prov].split()[0]} {'evid.' if rid.startswith('E2') else 'query'}", "f"))
    cols.append(("oracle", "Oracle", "f"))
    routers_only = [c[0] for c in cols if c[0] not in ("oracle",)]
    return latex_table(cols, rows, {},
                       "Answer F1 by HotpotQA question type and level on the validation split.", "tab:s6",
                       "Stored GPT-5.2 generations; Graph\\_Needed questions served by the hybrid backend. Every cell uses "
                       "validation questions only. Bold: best non-oracle value in each row. " + LEGEND,
                       row_best_cols=routers_only, first_col="Question type")


def stability_table(s: dict) -> str:
    rows = []
    for prov, rs in s.get("stability", {}).items():
        for rid, runs in rs.items():
            r1 = runs.get("run1", {})
            r2 = runs.get("run2", {})
            rows.append((f"{PROVIDER_LABEL[prov]}: {ROUTER_BY_ID[rid][2]}",
                         {"n": float(r1.get("n", 0)), "mad": max(r1.get("mean_abs_diff", 0), r2.get("mean_abs_diff", 0)),
                          "flip": max(r1.get("decision_flip_rate") or 0, r2.get("decision_flip_rate") or 0)}))
    cols = [("n", "Questions", "ms"), ("mad", "Max mean $|\\Delta p|$", "f"), ("flip", "Decision flips (\\%)", "pct")]
    worst = max((v["mad"] for _, v in rows), default=0.0)
    flips = max((v["flip"] for _, v in rows), default=0.0)
    t1 = latex_table(cols, rows, {}, "Determinism of decision-model answers over two repeated runs.", "tab:s10a",
                     "Validation questions, query-only condition, each repeat compared with the main run; values are the "
                     f"larger of the two repeats. Largest mean absolute probability change {worst:.1e}; largest share "
                     f"of flipped routing decisions {100 * flips:.1f}\\%. No bold: descriptive table. " + LEGEND)
    sens = s.get("latency_model", {}).get("sensitivity_reduction_vs_always_hybrid_by_rho", {})
    if not sens:
        return t1
    names = list(next(iter(sens.values())).keys())
    rows2 = []
    for rho, vals in sens.items():
        rows2.append((f"$C(g)/C(v)={rho}$", {n: vals[n] for n in names}))
    def lab(n):
        if n == "MLP":
            return "MLP"
        prov, rid = n.split(":")
        return f"{PROVIDER_LABEL[prov].split()[0]} {'evid.' if rid.startswith('E2') else 'query'}"
    cols2 = [(n, lab(n), "pct") for n in names]
    t2 = latex_table(cols2, rows2, {}, "Latency saving relative to Always-Hybrid as a function of the graph-to-vector "
                     "retrieval cost ratio.", "tab:s10b",
                     "Measured vector retrieval, generation and routing times; graph retrieval scaled to the stated ratio; "
                     "hybrid retrieval = vector + graph. Routing rates at each router's tuned threshold. The measured "
                     f"ratio in our deployment is {s['latency_model']['measured_constants']['ratio_graph_vector']:.1f}. "
                     "No bold: sensitivity analysis. " + LEGEND, first_col="Cost ratio")
    return t1 + "\n" + t2


def classifiers_table(s: dict) -> str:
    heur = json.loads((EXPERIMENTS_DIR / "5k_v2" / "heuristic_baseline_results.json").read_text(encoding="utf-8"))
    rows = [("MLP, SMOTE + focal loss", _best("5k_v2", "MLP-Binary (SMOTE+Focal)")),
            ("MLP, SMOTE", _best("5k_v2", "MLP-Binary (SMOTE)")),
            ("MLP, focal loss", _best("5k_v2", "MLP-Binary (Focal)")),
            ("MLP, plain", _best("5k_v2", "MLP-Binary (standard)"))]
    for name, label in (("LogisticRegression", "Logistic regression (L2, balanced)"),
                        ("GradientBoosting", "Gradient boosting (weighted)"),
                        ("RandomForest", "Random forest (balanced)"),
                        ("LinearSVC", "Linear SVC (balanced, calibrated)")):
        rows.append((label, _binary_sklearn(name)))
    rows.append(("Rule-based heuristic", {"accuracy": heur["accuracy"], "macro_f1": heur["macro_f1"], "gn_f1": heur["gn_f1"]}))
    cols = [("accuracy", "Acc.", "f"), ("macro_f1", "Macro-F1", "f"), ("gn_f1", "GN-F1", "f")]
    return latex_table(cols, rows, {c[0]: "max" for c in cols},
                       "Binary routing classifiers on the \\dimd{411} query features.", "tab:s2",
                       f"Validation split ($n{{=}}{s['main']['protocol']['n_val']}$), threshold 0.5. Sources: "
                       "\\texttt{experiments/5k\\_v2/comparison.json} (MLPs), "
                       "\\texttt{experiments/5k\\_v2\\_binary\\_sklearn/} (scikit-learn models with standardised "
                       "features, trained on the same binary split) and \\texttt{heuristic\\_baseline\\_results.json}. "
                       "Bold: best value per column. " + LEGEND)


def _prompt_block_table(blocks, caption, label, note_extra):
    from src.decision_prompts import question_set

    def esc(t: str) -> str:
        return (t.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%")
                 .replace("_", "\\_").replace("#", "\\#"))

    def quotes(t: str) -> str:  # opening single quotes for LaTeX
        import re
        return re.sub(r"(^|\s)'(?=\w)", r"\1`", t)
    lines = ["\\begin{table*}[!tp]", "\\centering", "\\footnotesize", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\begin{tabular}{p{0.27\\linewidth}p{0.65\\linewidth}}", "\\toprule", "Name & Wording \\\\", "\\midrule"]
    for cond, title in blocks:
        lines.append(f"\\multicolumn{{2}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for q in question_set(cond):
            lines.append(f"{{\\scriptsize\\texttt{{{esc(q.name)}}}}} & {quotes(esc(q.instructions))} \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}", "", "\\par\\smallskip\\parbox{\\linewidth}{\\footnotesize\\linespread{1}\\selectfont "
              + note_extra + " No bold: descriptive table. " + LEGEND + "}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


def prompts_table(s: dict) -> str:
    """Exact question wordings sent to both decision APIs (read from src/decision_prompts.py), in two tables."""
    from src.decision_prompts import PROMPT_VERSION
    common = (f"Prompt version {PROMPT_VERSION}. OpenAI requests use question type \\texttt{{predicate}}, Gemini "
              "requests type \\texttt{noul}; each returns the probability that the statement is true.")
    t1 = _prompt_block_table(
        [("query", "Zero-shot, question only (input: the question)"),
         ("evidence", "Evidence-conditioned (input: the question and its 10 vector passages)")],
        "Exact routing questions sent to GPT-6 Luna and Gemini Decision 2.", "tab:s0",
        "Inputs begin with ``Question: ...''; evidence inputs add ``Passages retrieved by similarity search:'' "
        "followed by the passages. " + common)
    t2 = _prompt_block_table(
        [("fewshot", "Few-shot (input: 16 labelled examples, then the question)"),
         ("diagnostics", "Diagnostic judgements used as router features (input: the question)")],
        "Exact few-shot and diagnostic questions sent to both decision models.", "tab:s0b", common)
    return t1 + "\n" + t2


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT)
    base = ap.parse_args().out_dir
    s = json.loads((base / "summary.json").read_text(encoding="utf-8"))
    out = base / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("tab_ceiling", ceiling_table), ("tab_failures", failures_table), ("tab_s1_wordings", wordings_table),
                     ("tab_s6_types", types_table), ("tab_s10_stability", stability_table), ("tab_s2_classifiers", classifiers_table), ("tab_s0_prompts", prompts_table)):
        (out / f"{name}.tex").write_text(fn(s), encoding="utf-8")
        print(f"wrote {out / name}.tex")


if __name__ == "__main__":
    main()
