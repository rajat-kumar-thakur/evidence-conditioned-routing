"""Tests for the decision-model router harness (no network: SDK clients are faked)."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.decision_clients import (
    DecisionResult,
    GeminiDecisionClient,
    JsonlCache,
    OpenAIDecisionClient,
    call_with_retry,
)
from src.decision_prompts import (
    Question,
    build_evidence_input,
    build_fewshot_input,
    build_query_input,
    question_set,
)
from src.decision_data import load_split


QS = [Question("a", "Is it a?"), Question("b", "Is it b?")]


# ---------------------------------------------------------------- OpenAI adapter
class _FakeOpenAIDecisions:
    def __init__(self, answers, input_tokens=42):
        self.calls = []
        self._answers = answers
        self._tokens = input_tokens

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            model=kwargs["model"],
            answers=self._answers,
            usage=SimpleNamespace(input_tokens=self._tokens),
        )


def _openai_client(answers):
    fake = _FakeOpenAIDecisions(answers)
    return OpenAIDecisionClient(client=SimpleNamespace(decisions=fake)), fake


def test_openai_request_shape_and_parsing():
    answers = [
        SimpleNamespace(type="predicate", name="a", probability=0.8),
        SimpleNamespace(type="predicate", name="b", probability=0.1),
    ]
    client, fake = _openai_client(answers)
    res = client.ask("Q?", QS)
    sent = fake.calls[0]
    assert sent["model"] == "gpt-6-luna"
    assert sent["input"] == "Q?"
    assert sent["questions"] == [
        {"type": "predicate", "name": "a", "instructions": "Is it a?"},
        {"type": "predicate", "name": "b", "instructions": "Is it b?"},
    ]
    assert res.probs == {"a": 0.8, "b": 0.1}
    assert res.input_tokens == 42
    assert res.refusals == [] and res.error is None
    assert res.latency_ms >= 0


def test_openai_refusal_becomes_none():
    answers = [
        SimpleNamespace(type="predicate", name="a", probability=0.3),
        SimpleNamespace(type="refusal", name="b"),
    ]
    client, _ = _openai_client(answers)
    res = client.ask("Q?", QS)
    assert res.probs == {"a": 0.3, "b": None}
    assert res.refusals == ["b"]


# ---------------------------------------------------------------- Gemini adapter
class _FakeGeminiDecisions:
    def __init__(self, answers=None, exc=None):
        self.calls = []
        self._answers = answers
        self._exc = exc

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._exc:
            raise self._exc
        return SimpleNamespace(
            answers=self._answers,
            usage=SimpleNamespace(total_input_tokens=17),
        )


def test_gemini_request_shape_and_parsing():
    fake = _FakeGeminiDecisions(answers={
        "a": SimpleNamespace(type="noul", noul=0.9, confidence=0.7),
        "b": SimpleNamespace(type="noul", noul=0.05, confidence=0.9),
    })
    client = GeminiDecisionClient(client=SimpleNamespace(decisions=fake))
    res = client.ask("Q?", QS)
    sent = fake.calls[0]
    assert sent["model"] == "gemini-decision-2"
    assert sent["questions"] == {
        "a": {"type": "noul", "instructions": "Is it a?"},
        "b": {"type": "noul", "instructions": "Is it b?"},
    }
    assert res.probs == {"a": 0.9, "b": 0.05}
    assert res.input_tokens == 17


class _SafetyError(Exception):
    code = 400


def test_gemini_safety_block_recorded_not_raised():
    fake = _FakeGeminiDecisions(exc=_SafetyError("safety"))
    client = GeminiDecisionClient(client=SimpleNamespace(decisions=fake))
    res = client.ask("Q?", QS)
    assert res.probs == {"a": None, "b": None}
    assert res.error and "safety" in res.error


# ---------------------------------------------------------------- retry
class _RateLimited(Exception):
    status_code = 429


def test_retry_on_rate_limit_then_success():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise _RateLimited("slow down")
        return "ok"

    assert call_with_retry(flaky, max_retries=5, base_delay=0.0) == "ok"
    assert calls["n"] == 3


def test_no_retry_on_client_error():
    class _BadRequest(Exception):
        status_code = 400

    def bad():
        raise _BadRequest("bad")

    with pytest.raises(_BadRequest):
        call_with_retry(bad, max_retries=5, base_delay=0.0)


# ---------------------------------------------------------------- cache
def test_jsonl_cache_roundtrip_and_resume(tmp_path):
    path = tmp_path / "raw.jsonl"
    cache = JsonlCache(path)
    key = ("openai", "gpt-6-luna", "v1", "query", "id1", 0)
    assert cache.get(key) is None
    res = DecisionResult(probs={"a": 0.5}, latency_ms=12.0, input_tokens=9, refusals=[], error=None, model="m")
    cache.put(key, res)
    reopened = JsonlCache(path)
    got = reopened.get(key)
    assert got is not None and got["probs"] == {"a": 0.5} and got["latency_ms"] == 12.0
    assert len(reopened) == 1


def test_cache_does_not_store_errors_as_hits(tmp_path):
    cache = JsonlCache(tmp_path / "raw.jsonl")
    key = ("gemini", "m", "v1", "query", "id1", 0)
    err = DecisionResult(probs={"a": None}, latency_ms=1.0, input_tokens=0, refusals=[], error="timeout", model="m")
    cache.put(key, err)
    assert cache.get(key) is None  # transient errors are retried on the next run


def test_cache_keeps_safety_blocks_as_hits(tmp_path):
    cache = JsonlCache(tmp_path / "raw.jsonl")
    key = ("gemini", "m", "v1", "query", "id1", 0)
    blocked = DecisionResult(probs={"a": None}, latency_ms=1.0, input_tokens=0, refusals=[],
                             error="blocked: safety", model="m")
    cache.put(key, blocked)
    assert cache.get(key) is not None  # deterministic blocks are not retried


# ---------------------------------------------------------------- prompts
def test_question_sets_have_valid_unique_names():
    for cond in ("query", "fewshot", "evidence", "diagnostics"):
        qs = question_set(cond)
        names = [q.name for q in qs]
        assert len(names) == len(set(names)) > 0
        for n in names:
            assert n.replace("_", "").isalnum() and len(n) <= 64


def test_input_builders():
    assert "Who?" in build_query_input("Who?")
    ev = build_evidence_input("Who?", "[1] passage")
    assert "Who?" in ev and "[1] passage" in ev
    fs = build_fewshot_input([("q1", 1), ("q2", 0)], "target?")
    assert fs.index("q1") < fs.index("target?") and fs.rstrip().endswith("target?")


# ---------------------------------------------------------------- split reproduction
def test_validation_split_matches_paper():
    split = load_split()
    assert len(split.ids) == 3722
    assert len(split.val_idx) == 745 and len(split.train_idx) == 2977
    assert np.bincount(split.y[split.val_idx]).tolist() == [601, 144]
    assert set(split.train_idx).isdisjoint(split.val_idx)
