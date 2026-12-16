import numpy as np
import pytest

from src.routing_metrics import (
    bootstrap_macro_f1_diff,
    bootstrap_mean_diff,
    holm_adjust,
    format_p,
    budget_threshold,
    classify_metrics,
    end_to_end,
    expected_calibration_error,
    oracle,
    prob_metrics,
    tune_threshold,
)


def test_classify_metrics_known_confusion():
    y = np.array([0, 0, 0, 1, 1])
    pred = np.array([0, 0, 1, 1, 0])
    m = classify_metrics(y, pred)
    assert m["confusion"] == [[2, 1], [1, 1]]
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["vs_f1"] == pytest.approx(2 * 2 / (2 * 2 + 1 + 1))
    assert m["gn_f1"] == pytest.approx(0.5)
    assert m["graph_rate"] == pytest.approx(0.4)


def test_tune_threshold_separable():
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.8])
    y = np.array([0, 0, 0, 1, 1])
    t = tune_threshold(s, y)
    assert 0.3 < t <= 0.7
    assert classify_metrics(y, s >= t)["macro_f1"] == pytest.approx(1.0)


def test_budget_threshold_hits_rate():
    s = np.linspace(0, 1, 101)
    t = budget_threshold(s, 0.2)
    assert (s >= t).mean() == pytest.approx(0.2, abs=0.011)


def test_ece_perfect_and_bad():
    y = np.array([0, 1] * 50)
    assert expected_calibration_error(y, np.full(100, 0.5)) == pytest.approx(0.0)
    assert expected_calibration_error(y, np.full(100, 0.95)) == pytest.approx(0.45)


def test_prob_metrics_auc():
    y = np.array([0, 0, 1, 1])
    m = prob_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["auroc"] == pytest.approx(1.0) and m["auprc"] == pytest.approx(1.0)


def test_bootstrap_mean_diff_null_and_effect():
    rng = np.random.RandomState(0)
    a = rng.rand(500)
    null = bootstrap_mean_diff(a, a + rng.normal(0, 0.01, 500), n=2000)
    assert null["ci_low"] < 0.01 and null["ci_high"] > -0.01
    effect = bootstrap_mean_diff(a + 0.2, a, n=2000)
    assert effect["diff"] == pytest.approx(0.2)
    assert effect["p_value"] < 0.001 and effect["ci_low"] > 0.15


def test_holm_adjust_known_values():
    adj = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03)        # 3 * 0.01
    assert adj["c"] == pytest.approx(0.06)        # 2 * 0.03
    assert adj["b"] == pytest.approx(0.06)        # max(1 * 0.04, previous 0.06): monotone
    assert holm_adjust({"x": 0.9, "y": 0.8})["x"] == 1.0


def test_bootstrap_macro_f1_diff_identical_is_zero():
    rng = np.random.RandomState(1)
    y = rng.randint(0, 2, 300)
    pred = rng.randint(0, 2, 300)
    r = bootstrap_macro_f1_diff(y, pred, pred, n=200)
    assert r["diff"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0
    better = bootstrap_macro_f1_diff(y, y, pred, n=500)
    assert better["diff"] > 0.3 and better["ci_low"] > 0


def test_format_p():
    assert format_p(0.0, 10000) == "< 1e-04"
    assert format_p(0.0312) == "0.0312"


def test_end_to_end_and_oracle():
    outs = [
        {"vector_f1": 1.0, "vector_em": 1.0, "graph_f1": 0.0, "graph_em": 0.0, "hybrid_f1": 0.5, "hybrid_em": 0.0},
        {"vector_f1": 0.0, "vector_em": 0.0, "graph_f1": 1.0, "graph_em": 1.0, "hybrid_f1": 0.8, "hybrid_em": 0.0},
    ]
    assert end_to_end(np.array([0, 1]), outs, "graph")["f1"] == pytest.approx(1.0)
    assert end_to_end(np.array([0, 1]), outs, "hybrid")["f1"] == pytest.approx(0.9)
    assert end_to_end(np.array([1, 0]), outs, "graph")["f1"] == pytest.approx(0.0)
    assert oracle(outs)["f1"] == pytest.approx(1.0)
    assert oracle(outs, ("vector", "hybrid"))["f1"] == pytest.approx(0.9)
