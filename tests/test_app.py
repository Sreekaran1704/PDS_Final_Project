"""Tests for the public web app's LLM usage limits and the LLM call's wait cap (no network)."""
import importlib.util
from pathlib import Path

import pytest

SERVER = Path(__file__).resolve().parents[1] / "app" / "server.py"
spec = importlib.util.spec_from_file_location("app_server", SERVER)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


def test_budget_caps_per_visitor_and_per_day():
    budget = server.LLMBudget(daily=3, per_ip_hourly=2)
    assert budget.check("a") is None
    budget.record("a")
    budget.record("a")
    assert "this hour" in budget.check("a")       # visitor a hit the hourly cap
    assert budget.check("b") is None              # visitor b is unaffected
    budget.record("b")
    assert budget.remaining_today() == 0
    assert "daily limit" in budget.check("c")     # nobody gets more today


def test_budget_without_limits_never_refuses():
    budget = server.LLMBudget(daily=None, per_ip_hourly=None)
    for _ in range(100):
        assert budget.check("a") is None
        budget.record("a")
    assert budget.remaining_today() is None


def test_llm_gives_up_when_rate_limit_wait_is_too_long(monkeypatch):
    import requests

    from readmission import explain as ex
    from test_context_and_rag import _FakeResponse, _grounding

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(requests, "post",
                        lambda *a, **k: _FakeResponse(429, headers={"retry-after": "3600"}))
    slept = []
    monkeypatch.setattr("readmission.explain.time.sleep", slept.append)
    with pytest.raises(RuntimeError, match="rate limit"):
        ex.explain_with_llm(_grounding(["HP-01"], best=["HP-01"]), max_wait=10)
    assert slept == []  # did not wait an hour
    e = ex.explain(_grounding(["HP-01"], best=["HP-01"]), backend="llm", max_wait=10)
    assert e.backend == "template" and "LLM unavailable" in e.note
