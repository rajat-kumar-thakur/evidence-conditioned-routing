"""
Statistical significance testing for AdaptiveRAG experiments.

Implements:
- Paired t-test (per-sample F1 comparison)
- Bootstrap confidence intervals (1000 resamples)
- Cohen's d effect size
- McNemar's test (routing accuracy comparison)
- LaTeX table generation for paper
"""
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from scipy import stats

from .config import EXPERIMENTS_DIR


def paired_ttest(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    name_a: str = "Model A",
    name_b: str = "Model B",
) -> Dict:
    """
    Paired t-test comparing per-sample scores of two models.

    Args:
        scores_a: Per-sample F1 scores for model A.
        scores_b: Per-sample F1 scores for model B.
        name_a: Name of model A.
        name_b: Name of model B.

    Returns:
        Dict with t-statistic, p-value, means, etc.
    """
    assert len(scores_a) == len(scores_b), "Score arrays must have same length"

    diff = scores_a - scores_b
    t_stat, p_value = stats.ttest_rel(scores_a, scores_b)

    return {
        "test": "paired_ttest",
        "model_a": name_a,
        "model_b": name_b,
        "mean_a": float(np.mean(scores_a)),
        "mean_b": float(np.mean(scores_b)),
        "mean_diff": float(np.mean(diff)),
        "std_diff": float(np.std(diff, ddof=1)),
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "significant_005": bool(p_value < 0.05),
        "significant_001": bool(p_value < 0.01),
        "n_samples": len(scores_a),
    }


def bootstrap_ci(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
    name_a: str = "Model A",
    name_b: str = "Model B",
) -> Dict:
    """
    Bootstrap confidence interval for the difference in mean scores.

    Args:
        scores_a: Per-sample scores for model A.
        scores_b: Per-sample scores for model B.
        n_bootstrap: Number of bootstrap resamples.
        ci_level: Confidence level (e.g. 0.95 for 95% CI).
        seed: Random seed.

    Returns:
        Dict with CI bounds, observed difference, p-value estimate.
    """
    assert len(scores_a) == len(scores_b)

    rng = np.random.RandomState(seed)
    n = len(scores_a)
    observed_diff = float(np.mean(scores_a) - np.mean(scores_b))

    boot_diffs = np.zeros(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        boot_diffs[i] = np.mean(scores_a[idx]) - np.mean(scores_b[idx])

    alpha = 1 - ci_level
    ci_lower = float(np.percentile(boot_diffs, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_diffs, 100 * (1 - alpha / 2)))

    # Bootstrap p-value: proportion of bootstrap diffs <= 0 (one-sided)
    # For two-sided: proportion of |diffs| >= |observed|
    p_value_twosided = float(np.mean(np.abs(boot_diffs) >= abs(observed_diff)))

    return {
        "test": "bootstrap_ci",
        "model_a": name_a,
        "model_b": name_b,
        "observed_diff": observed_diff,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "ci_level": ci_level,
        "n_bootstrap": n_bootstrap,
        "bootstrap_mean_diff": float(np.mean(boot_diffs)),
        "bootstrap_std_diff": float(np.std(boot_diffs)),
        "p_value_twosided": p_value_twosided,
        "ci_excludes_zero": bool(ci_lower > 0 or ci_upper < 0),
        "n_samples": n,
    }


def cohens_d(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    name_a: str = "Model A",
    name_b: str = "Model B",
) -> Dict:
    """
    Cohen's d effect size for paired samples.

    Interpretation:
    - |d| < 0.2: negligible
    - 0.2 <= |d| < 0.5: small
    - 0.5 <= |d| < 0.8: medium
    - |d| >= 0.8: large
    """
    diff = scores_a - scores_b
    d = float(np.mean(diff) / max(np.std(diff, ddof=1), 1e-10))

    if abs(d) < 0.2:
        interpretation = "negligible"
    elif abs(d) < 0.5:
        interpretation = "small"
    elif abs(d) < 0.8:
        interpretation = "medium"
    else:
        interpretation = "large"

    return {
        "test": "cohens_d",
        "model_a": name_a,
        "model_b": name_b,
        "d": d,
        "interpretation": interpretation,
        "mean_diff": float(np.mean(diff)),
        "std_diff": float(np.std(diff, ddof=1)),
        "n_samples": len(scores_a),
    }


def mcnemars_test(
    correct_a: np.ndarray,
    correct_b: np.ndarray,
    name_a: str = "Model A",
    name_b: str = "Model B",
) -> Dict:
    """
    McNemar's test for comparing two classifiers' accuracy.

    Args:
        correct_a: Boolean array — True where model A is correct.
        correct_b: Boolean array — True where model B is correct.

    Returns:
        Dict with chi2 statistic, p-value, contingency counts.
    """
    assert len(correct_a) == len(correct_b)

    # Contingency table
    # b=1 means correct_b is True
    both_correct = np.sum(correct_a & correct_b)
    a_only = np.sum(correct_a & ~correct_b)     # A correct, B wrong
    b_only = np.sum(~correct_a & correct_b)     # B correct, A wrong
    both_wrong = np.sum(~correct_a & ~correct_b)

    # McNemar's with continuity correction
    n_discordant = a_only + b_only
    if n_discordant == 0:
        chi2 = 0.0
        p_value = 1.0
    else:
        chi2 = float((abs(a_only - b_only) - 1) ** 2 / n_discordant)
        p_value = float(1 - stats.chi2.cdf(chi2, df=1))

    return {
        "test": "mcnemars",
        "model_a": name_a,
        "model_b": name_b,
        "both_correct": int(both_correct),
        "a_only_correct": int(a_only),
        "b_only_correct": int(b_only),
        "both_wrong": int(both_wrong),
        "n_discordant": int(n_discordant),
        "chi2": chi2,
        "p_value": p_value,
        "significant_005": bool(p_value < 0.05),
        "n_samples": len(correct_a),
    }


def run_full_comparison(
    router_scores: np.ndarray,
    baseline_scores_dict: Dict[str, np.ndarray],
    router_correct: np.ndarray = None,
    baseline_correct_dict: Dict[str, np.ndarray] = None,
    router_name: str = "AdaptiveRAG",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, List[Dict]]:
    """
    Run all statistical tests comparing router vs each baseline.

    Args:
        router_scores: Per-sample F1 for the router.
        baseline_scores_dict: {baseline_name: per-sample F1 array}.
        router_correct: Boolean array of correct routing predictions.
        baseline_correct_dict: {baseline_name: boolean correct array}.

    Returns:
        Dict with test results organized by test type.
    """
    results = {
        "paired_ttest": [],
        "bootstrap_ci": [],
        "cohens_d": [],
        "mcnemars": [],
    }

    for baseline_name, baseline_scores in baseline_scores_dict.items():
        print(f"\n  Testing: {router_name} vs {baseline_name}")

        results["paired_ttest"].append(
            paired_ttest(router_scores, baseline_scores, router_name, baseline_name)
        )
        results["bootstrap_ci"].append(
            bootstrap_ci(router_scores, baseline_scores, n_bootstrap, 0.95, seed,
                         router_name, baseline_name)
        )
        results["cohens_d"].append(
            cohens_d(router_scores, baseline_scores, router_name, baseline_name)
        )

        if router_correct is not None and baseline_correct_dict and baseline_name in baseline_correct_dict:
            results["mcnemars"].append(
                mcnemars_test(router_correct, baseline_correct_dict[baseline_name],
                              router_name, baseline_name)
            )

    return results


def generate_latex_table(results: Dict[str, List[Dict]], caption: str = "") -> str:
    """
    Generate LaTeX table summarizing statistical tests.

    Returns:
        LaTeX string for the comparison table.
    """
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{" + (caption or "Statistical significance of AdaptiveRAG vs baselines.") + "}")
    lines.append(r"\label{tab:significance}")
    lines.append(r"\begin{tabular}{lcccccc}")
    lines.append(r"\toprule")
    lines.append(r"Baseline & $\Delta$F1 & 95\% CI & $t$ & $p$ & Cohen's $d$ & Sig. \\")
    lines.append(r"\midrule")

    # Match results across tests by baseline name
    ttest_map = {r["model_b"]: r for r in results.get("paired_ttest", [])}
    boot_map = {r["model_b"]: r for r in results.get("bootstrap_ci", [])}
    cohen_map = {r["model_b"]: r for r in results.get("cohens_d", [])}

    for baseline_name in ttest_map:
        tt = ttest_map[baseline_name]
        bt = boot_map.get(baseline_name, {})
        cd = cohen_map.get(baseline_name, {})

        delta = tt.get("mean_diff", 0)
        ci_lo = bt.get("ci_lower", 0)
        ci_hi = bt.get("ci_upper", 0)
        t_val = tt.get("t_statistic", 0)
        p_val = tt.get("p_value", 1)
        d_val = cd.get("d", 0)

        sig = ""
        if p_val < 0.001:
            sig = "***"
        elif p_val < 0.01:
            sig = "**"
        elif p_val < 0.05:
            sig = "*"

        lines.append(
            f"  {baseline_name} & {delta:+.4f} & [{ci_lo:+.4f}, {ci_hi:+.4f}] "
            f"& {t_val:.2f} & {p_val:.4f} & {d_val:.3f} & {sig} \\\\"
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def generate_mcnemar_latex(results: Dict[str, List[Dict]]) -> str:
    """Generate LaTeX table for McNemar's test results."""
    mcnemar_results = results.get("mcnemars", [])
    if not mcnemar_results:
        return ""

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{McNemar's test for routing accuracy.}")
    lines.append(r"\label{tab:mcnemar}")
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\toprule")
    lines.append(r"Baseline & $n_{01}$ & $n_{10}$ & $\chi^2$ & $p$ \\")
    lines.append(r"\midrule")

    for r in mcnemar_results:
        sig = "*" if r["significant_005"] else ""
        lines.append(
            f"  {r['model_b']} & {r['a_only_correct']} & {r['b_only_correct']} "
            f"& {r['chi2']:.2f} & {r['p_value']:.4f}{sig} \\\\"
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def run_from_experiment(
    exp_dir: str = "5k_v2",
    router_model: str = "router_binary_smote_focal.pt",
    seed: int = 42,
    n_bootstrap: int = 1000,
) -> Dict:
    """
    Run statistical tests using saved experiment data.

    Loads per-sample predictions from the experiment directory,
    computes per-sample metrics, and runs all significance tests.
    """
    exp_path = EXPERIMENTS_DIR / exp_dir

    # Load features and labels
    features_path = exp_path / "router_training_features.npy"
    labels_path = exp_path / "router_binary_labels.npy"
    if not labels_path.exists():
        labels_path = exp_path / "router_training_binary_labels.npy"
    if not labels_path.exists():
        labels_path = exp_path / "router_training_labels.npy"

    X = np.load(features_path)
    y = np.load(labels_path)

    # Split same as training
    from sklearn.model_selection import train_test_split
    _, X_val, _, y_val = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    n_val = len(y_val)
    num_classes = len(np.unique(y_val))

    # Load and evaluate router model
    import torch
    from .router import RouterMLP

    device = torch.device("cpu")
    model_path = exp_path / router_model
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    model = RouterMLP(
        input_dim=X.shape[1],
        hidden_dims=[64, 32],
        num_classes=num_classes,
        dropout=0.0,
    )
    if "model_state" in checkpoint:
        model.load_state_dict(checkpoint["model_state"])
    elif "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    with torch.no_grad():
        X_val_t = torch.FloatTensor(X_val)
        router_preds = model.predict(X_val_t).numpy()

    # Per-sample correctness (1 if correct, 0 if wrong)
    router_correct = (router_preds == y_val).astype(np.float32)

    # Baseline predictions
    baseline_preds = {}

    # Always-Vector (class 0 = VECTOR_SUFFICIENT)
    baseline_preds["Always-Vector"] = np.zeros(n_val, dtype=int)

    # Always-Graph (class 1 = GRAPH_NEEDED)
    baseline_preds["Always-Graph"] = np.ones(n_val, dtype=int)

    # Majority class (class 0)
    baseline_preds["Majority-Class"] = np.zeros(n_val, dtype=int)

    # Random (proportional to training distribution)
    rng = np.random.RandomState(seed)
    class_counts = np.bincount(y, minlength=num_classes)
    class_probs = class_counts / class_counts.sum()
    baseline_preds["Random"] = rng.choice(num_classes, size=n_val, p=class_probs)

    # Compute per-sample scores (1=correct, 0=wrong) for each baseline
    baseline_scores = {}
    baseline_correct = {}
    for name, preds in baseline_preds.items():
        correct = (preds == y_val).astype(np.float32)
        baseline_scores[name] = correct
        baseline_correct[name] = correct.astype(bool)

    router_scores = router_correct
    router_correct_bool = router_correct.astype(bool)

    print(f"\nStatistical Significance Tests")
    print(f"Experiment: {exp_dir}, Model: {router_model}")
    print(f"Validation samples: {n_val}")
    print(f"Router accuracy: {router_correct.mean():.4f}")
    for name, scores in baseline_scores.items():
        print(f"  {name} accuracy: {scores.mean():.4f}")

    # Run all tests
    all_results = run_full_comparison(
        router_scores, baseline_scores,
        router_correct_bool, baseline_correct,
        router_name="AdaptiveRAG",
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    # Generate LaTeX tables
    latex_main = generate_latex_table(all_results)
    latex_mcnemar = generate_mcnemar_latex(all_results)

    # Save results
    output = {
        "experiment": exp_dir,
        "model": router_model,
        "n_val": n_val,
        "router_accuracy": float(router_correct.mean()),
        "baseline_accuracies": {n: float(s.mean()) for n, s in baseline_scores.items()},
        "tests": all_results,
        "latex_main_table": latex_main,
        "latex_mcnemar_table": latex_mcnemar,
    }

    output_path = exp_path / "statistical_tests.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved: {output_path}")

    latex_path = exp_path / "significance_tables.tex"
    with open(latex_path, "w") as f:
        f.write("% Auto-generated significance tables\n\n")
        f.write(latex_main)
        f.write("\n\n")
        if latex_mcnemar:
            f.write(latex_mcnemar)
    print(f"LaTeX tables saved: {latex_path}")

    # Print summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    for tt in all_results["paired_ttest"]:
        sig = "YES" if tt["significant_005"] else "no"
        print(f"  {tt['model_a']} vs {tt['model_b']}: "
              f"delta={tt['mean_diff']:+.4f}, p={tt['p_value']:.4f}, sig={sig}")

    for cd in all_results["cohens_d"]:
        print(f"  Effect size vs {cd['model_b']}: d={cd['d']:.3f} ({cd['interpretation']})")

    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Statistical significance tests")
    parser.add_argument("--exp-dir", default="5k_v2", help="Experiment directory")
    parser.add_argument("--model", default="router_binary_smote_focal.pt", help="Model filename")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Bootstrap resamples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    run_from_experiment(
        exp_dir=args.exp_dir,
        router_model=args.model,
        seed=args.seed,
        n_bootstrap=args.n_bootstrap,
    )
