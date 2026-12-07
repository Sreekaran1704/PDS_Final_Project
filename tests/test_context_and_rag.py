"""Offline tests for the context and RAG modules (no network, no embedding model download)."""
from datetime import date

import numpy as np
import pandas as pd

from readmission.context import (DischargeContext, build_context, follow_up_window, holidays_between,
                                 simulate_discharge_dates)
from readmission.explain import (CITATION, Grounding, Passage, explain, load_knowledge,
                                 retrieval_queries)


def test_knowledge_base_parses_with_unique_ids():
    passages = load_knowledge()
    ids = [p.id for p in passages]
    assert len(ids) == len(set(ids)) >= 20
    assert {"HP-01", "HP-13", "EV-01"} <= set(ids)
    assert all(p.text for p in passages)
    # every evidence passage names its source
    assert all("Source:" in p.text for p in passages if p.id.startswith("EV"))


def test_follow_up_window_and_holidays():
    start, end = follow_up_window("High", date(2026, 12, 22))
    assert (start, end) == (date(2026, 12, 24), date(2026, 12, 27))
    names = [name for _, name in holidays_between(start, end)]
    assert any("Christmas" in n for n in names)


def test_context_without_fetch_is_offline_and_mentions_rule():
    ctx = build_context("Low", date(2026, 6, 1), fetch=False)
    facts = ctx.as_facts()
    assert "HP-01" in facts[0]
    assert any("not requested" in f for f in facts)


def test_simulated_dates_follow_encounter_order():
    cohort = pd.DataFrame({"encounter_id": [50, 10, 30, 20]})
    dates = simulate_discharge_dates(cohort, "2015-01-01", "2015-01-31")
    assert dates.loc[1] == pd.Timestamp("2015-01-01") and dates.loc[0] == pd.Timestamp("2015-01-31")
    assert dates.loc[1] < dates.loc[3] < dates.loc[2] < dates.loc[0]


def _x(**overrides):
    base = {"number_inpatient": 0, "discharge_group": "Home", "a1c_tested": 1, "a1c_high": 0,
            "glucose_high": 0, "med_change": 0, "n_drug_dose_changes": 0, "time_in_hospital": 3, "age": 55}
    base.update(overrides)
    return pd.Series(base)


def test_retrieval_queries_follow_patient_situation():
    plain = retrieval_queries(_x(), "Low", [])
    assert len(plain) == 2  # tier rule + model-use rule only
    busy = retrieval_queries(_x(number_inpatient=2, a1c_tested=0, discharge_group="Post-acute care",
                                med_change=1, time_in_hospital=9, age=85), "High",
                             ["Public holiday(s) inside the follow-up window: Christmas Day (25 Dec)."])
    text = " ".join(busy)
    for phrase in ["prior inpatient", "skilled nursing", "HbA1c was not measured", "medication changed",
                   "length of stay", "older age", "public holiday"]:
        assert phrase in text


def _grounding(passage_ids, best):
    passages = {p.id: p for p in load_knowledge()}
    g = Grounding(patient_id=1, probability=0.3, tier="High", patient_facts=["Age band [70-80)."],
                  drivers=[{"feature": "number_inpatient", "label": "inpatient admissions in past year",
                            "value": 3, "contribution": 0.8, "direction": "raises risk"}],
                  similar={"k": 50, "readmitted": 10, "rate": 0.2}, context_facts=[])
    g.passages = [(passages[i], 0.7, "q") for i in passage_ids]
    g.best_match_ids = set(best)
    return g


def test_template_explanation_cites_only_retrieved_passages():
    g = _grounding(["HP-01", "HP-02", "HP-07", "HP-13"], best=["HP-01", "HP-02", "HP-13"])
    e = explain(g, backend="template")
    assert e.backend == "template" and e.invalid_citations == []
    assert "High: physician phone call" in e.text
    assert "HP-02" in e.cited
    assert "HP-07" not in e.cited  # retrieved but not a best match: the template leaves it out


class _FakeResponse:
    def __init__(self, status, payload=None, headers=None):
        self.status_code, self._payload, self.headers = status, payload or {}, headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def test_llm_backend_request_retry_and_citation_check(monkeypatch):
    """Fakes the Groq API: first a 429 rate-limit reply, then an answer with one invented citation."""
    import requests

    calls = []
    replies = [
        _FakeResponse(429, headers={"retry-after": "0"}),
        _FakeResponse(200, {"choices": [{"message": {"content":
            "<think>hidden</think>**Why this patient is High risk**\n- Prior admissions [HP-02] [HP-99]"}}]}),
    ]

    def fake_post(url, json, headers, timeout):
        calls.append((url, json, headers))
        return replies.pop(0)

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr("readmission.explain.time.sleep", lambda s: None)

    e = explain(_grounding(["HP-01", "HP-02"], best=["HP-01"]))  # 'auto' picks the LLM when a key is set
    assert e.backend.startswith("llm") and len(calls) == 2
    url, body, headers = calls[-1]
    assert url.endswith("/chat/completions") and headers["Authorization"] == "Bearer test-key"
    assert body["model"] == "openai/gpt-oss-120b" and body["temperature"] == 0
    assert body["reasoning_effort"] == "medium" and body["include_reasoning"] is False
    assert "<patient_data>" in body["messages"][1]["content"]
    assert "<think>" not in e.text
    assert e.cited == ["HP-02", "HP-99"] and e.invalid_citations == ["HP-99"]


def test_env_file_loading(tmp_path, monkeypatch):
    from readmission.explain import load_env_file

    env = tmp_path / ".env"
    env.write_text("# comment\nGROQ_API_KEY=\nFOO_TEST_KEY=\"abc123\"\nBAR_TEST_KEY=from-file\n")
    monkeypatch.delenv("FOO_TEST_KEY", raising=False)
    monkeypatch.setenv("BAR_TEST_KEY", "from-shell")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    load_env_file(env)
    import os
    assert os.environ["FOO_TEST_KEY"] == "abc123"          # quotes stripped
    assert os.environ["BAR_TEST_KEY"] == "from-shell"      # existing variable wins
    assert "GROQ_API_KEY" not in os.environ                # empty placeholder is ignored
    monkeypatch.delenv("FOO_TEST_KEY")


def test_no_key_falls_back_to_template(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    e = explain(_grounding(["HP-01"], best=["HP-01"]))
    assert e.backend == "template" and "GROQ_API_KEY" in e.note


def test_normalize_citations_handles_llm_formats():
    from readmission.explain import normalize_citations

    assert normalize_citations("see (HP‑06, HP‑07).") == "see [HP-06] [HP-07]."
    assert normalize_citations("【EV-10】") == "[EV-10]"
    assert normalize_citations("[HP-01] stays") == "[HP-01] stays"
    assert normalize_citations("rules HP–05 and (EV-01)") == "rules [HP-05] and [EV-01]"
    assert normalize_citations("follow‑up") == "follow-up"


def test_citation_check_flags_invented_sources():
    g = _grounding(["HP-01"], best=["HP-01"])
    fake_text = "Do X [HP-01] and Y [HP-99] [EV-05]."
    cited = set(CITATION.findall(fake_text))
    assert cited - g.passage_ids() == {"HP-99", "EV-05"}
