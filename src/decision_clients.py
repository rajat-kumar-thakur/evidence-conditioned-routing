"""
Provider adapters for calibrated yes/no "decision" models, behind one interface.

- OpenAI Decisions API: ``client.decisions.create(model="gpt-6-luna", questions=[...])``,
  answers ``predicate.probability`` or ``refusal``.
- Gemini Decisions API (v1beta): ``client.decisions.create(model="gemini-decision-2",
  questions={name: {...}})``, answers ``noul.noul``; safety blocks are HTTP 400.

Both return a ``DecisionResult`` whose ``probs`` maps question name -> P(yes) or None.
``JsonlCache`` makes long runs resumable: answered keys are skipped on re-run.
"""
from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .decision_prompts import Question

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
GEMINI_SAFETY_CODES = ("safety", "prohibited_content", "blocklist", "image_safety", "content_blocked")
BLOCKED_PREFIX = "blocked:"


@dataclass
class DecisionResult:
    probs: Dict[str, Optional[float]]
    latency_ms: float
    input_tokens: int
    refusals: List[str] = field(default_factory=list)
    error: Optional[str] = None
    model: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _status_of(exc: BaseException) -> Optional[int]:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    return None


def _is_retryable(exc: BaseException) -> bool:
    status = _status_of(exc)
    if status is not None:
        return status in RETRYABLE_STATUS
    name = type(exc).__name__.lower()
    # e.g. openai.APIConnectionError, httpx.ConnectError / ReadTimeout / RemoteProtocolError
    return any(k in name for k in ("connect", "timeout", "protocol", "readerror"))


def call_with_retry(fn: Callable[[], Any], max_retries: int = 6, base_delay: float = 1.0) -> Any:
    """Call ``fn``; on rate-limit/server/connection errors retry with jittered exponential backoff."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - classified below
            if attempt == max_retries or not _is_retryable(exc):
                raise
            time.sleep(base_delay * (2 ** attempt) * (0.5 + random.random()))
    raise AssertionError("unreachable")


def _timed(fn: Callable[[], Any]) -> Callable[[], Tuple[Any, float]]:
    """Wrap ``fn`` so each attempt reports its own wall-clock time (retry sleeps excluded)."""
    def attempt():
        t0 = time.perf_counter()
        out = fn()
        return out, (time.perf_counter() - t0) * 1000.0
    return attempt


class OpenAIDecisionClient:
    provider = "openai"

    def __init__(self, model: str = "gpt-6-luna", client: Any = None, max_retries: int = 6):
        if client is None:
            from openai import OpenAI
            client = OpenAI(max_retries=0)  # retries handled here so latency excludes backoff
        self._client = client
        self.model = model
        self._max_retries = max_retries

    def ask(self, input_text: str, questions: Sequence[Question]) -> DecisionResult:
        payload = [{"type": "predicate", "name": q.name, "instructions": q.instructions} for q in questions]
        call = _timed(lambda: self._client.decisions.create(model=self.model, input=input_text, questions=payload))
        try:
            resp, ms = call_with_retry(call, self._max_retries)
        except Exception as exc:  # noqa: BLE001
            status = _status_of(exc)
            if status is not None and 400 <= status < 500 and status not in RETRYABLE_STATUS:
                raise  # malformed request: a bug, not a data point
            return DecisionResult({q.name: None for q in questions}, 0.0, 0, error=f"{type(exc).__name__}: {exc}"[:500],
                                  model=self.model)
        probs: Dict[str, Optional[float]] = {q.name: None for q in questions}
        refusals: List[str] = []
        for i, ans in enumerate(resp.answers):
            name = getattr(ans, "name", None) or questions[i].name
            if ans.type == "predicate":
                probs[name] = float(ans.probability)
            else:
                refusals.append(name)
        usage = getattr(resp, "usage", None)
        return DecisionResult(probs, ms, int(getattr(usage, "input_tokens", 0) or 0), refusals, None,
                              getattr(resp, "model", self.model))


class GeminiDecisionClient:
    provider = "gemini"

    def __init__(self, model: str = "gemini-decision-2", client: Any = None, max_retries: int = 6):
        if client is None:
            from google import genai
            client = genai.Client(http_options={"api_version": "v1beta"})
        self._client = client
        self.model = model
        self._max_retries = max_retries

    def ask(self, input_text: str, questions: Sequence[Question]) -> DecisionResult:
        payload = {q.name: {"type": "noul", "instructions": q.instructions} for q in questions}
        call = _timed(lambda: self._client.decisions.create(model=self.model, input=input_text, questions=payload))
        empty = {q.name: None for q in questions}
        try:
            resp, ms = call_with_retry(call, self._max_retries)
        except Exception as exc:  # noqa: BLE001
            msg = f"{type(exc).__name__}: {exc}"[:500]
            if _status_of(exc) == 400 and any(code in str(exc).lower() for code in GEMINI_SAFETY_CODES):
                return DecisionResult(dict(empty), 0.0, 0, error=BLOCKED_PREFIX + " " + msg, model=self.model)
            if _status_of(exc) is not None and 400 <= _status_of(exc) < 500 and _status_of(exc) not in RETRYABLE_STATUS:
                raise  # malformed request: a bug, not a data point
            return DecisionResult(dict(empty), 0.0, 0, error=msg, model=self.model)
        feedback = getattr(resp, "prompt_feedback", None)
        block = getattr(feedback, "block_reason", None) if feedback is not None else None
        if block and not resp.answers:
            return DecisionResult(dict(empty), ms, 0, error=f"{BLOCKED_PREFIX} {block}", model=self.model)
        answers = resp.answers or {}
        probs: Dict[str, Optional[float]] = dict(empty)
        refusals: List[str] = []
        for q in questions:
            ans = answers.get(q.name) if isinstance(answers, dict) else getattr(answers, q.name, None)
            if ans is not None and getattr(ans, "noul", None) is not None:
                probs[q.name] = float(ans.noul)
            else:
                refusals.append(q.name)
        usage = getattr(resp, "usage", None)
        return DecisionResult(probs, ms, int(getattr(usage, "total_input_tokens", 0) or 0), refusals, None, self.model)


def make_client(provider: str, model: Optional[str] = None):
    if provider == "openai":
        return OpenAIDecisionClient(model or "gpt-6-luna")
    if provider == "gemini":
        return GeminiDecisionClient(model or "gemini-decision-2")
    raise ValueError(f"unknown provider: {provider}")


class JsonlCache:
    """Append-only JSONL store of decision results keyed by a tuple.

    A key counts as answered if its latest record has no error or was a deterministic
    safety block; transient failures are retried on the next run.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rec = json.loads(line)
                        self._records[rec["key"]] = rec

    @staticmethod
    def _k(key: Tuple) -> str:
        return "|".join(str(part) for part in key)

    def get(self, key: Tuple) -> Optional[Dict[str, Any]]:
        rec = self._records.get(self._k(key))
        if rec is None:
            return None
        err = rec.get("error")
        return rec if err is None or str(err).startswith(BLOCKED_PREFIX) else None

    def put(self, key: Tuple, result: DecisionResult, **extra: Any) -> None:
        rec = {"key": self._k(key), **result.to_dict(), **extra, "ts": time.time()}
        line = json.dumps(rec, ensure_ascii=False)
        with self._lock:
            self._records[rec["key"]] = rec
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def records(self) -> List[Dict[str, Any]]:
        return list(self._records.values())

    def __len__(self) -> int:
        return len(self._records)
