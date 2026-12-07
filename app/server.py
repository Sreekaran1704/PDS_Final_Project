"""Web app: browse test-set patients and explain one patient's readmission risk.

Run locally from the repo root:
    .venv/bin/python app/server.py            # then open http://localhost:8000

Run publicly (e.g. a Hugging Face Space, see deploy/huggingface/):
    python app/server.py --public             # listens on 0.0.0.0:$PORT with LLM usage limits

Uses only Python's standard-library HTTP server. Startup rebuilds the final LightGBM model exactly as
the notebooks do (same seed). The free LLM (Groq) is called only when someone opens a patient with
"Use free LLM" ticked: one call per patient, cached and shared for as long as the server runs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict, deque
from datetime import date
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from readmission.context import build_context  # noqa: E402
from readmission.data import load_cohort  # noqa: E402
from readmission.evaluation import ranking_metrics, risk_tiers  # noqa: E402
from readmission.explain import (GROQ_MODEL, KnowledgeRetriever, SimilarPatients,  # noqa: E402
                                 build_grounding, explain, has_llm_key, load_knowledge)
from readmission.features import build_features  # noqa: E402
from readmission.modeling import fit_lightgbm, split_data  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
TIERS = ["High", "Medium", "Low"]


class LLMBudget:
    """Caps live LLM calls so a public page can't use up the free Groq quota.

    Groq's free tier for gpt-oss-120b allows 200K tokens a day, and one explanation uses roughly
    3–4K tokens including hidden reasoning, so the default daily cap is 40 calls. Cached patients
    don't count. None means no limit (local use).
    """

    def __init__(self, daily: int | None, per_ip_hourly: int | None):
        self.daily, self.per_ip_hourly = daily, per_ip_hourly
        self.day, self.used_today = date.today(), 0
        self.by_ip: dict[str, deque] = defaultdict(deque)

    def _roll(self):
        if date.today() != self.day:
            self.day, self.used_today = date.today(), 0

    def remaining_today(self) -> int | None:
        self._roll()
        return None if self.daily is None else max(0, self.daily - self.used_today)

    def check(self, ip: str) -> str | None:
        """Returns why a call isn't allowed, or None if it is."""
        self._roll()
        if self.daily is not None and self.used_today >= self.daily:
            return "The free LLM's daily limit for this demo is used up; showing the template. Try again tomorrow."
        if self.per_ip_hourly is not None:
            calls = self.by_ip[ip]
            while calls and calls[0] < time.time() - 3600:
                calls.popleft()
            if len(calls) >= self.per_ip_hourly:
                return (f"You've used {self.per_ip_hourly} free LLM explanation{'s' if self.per_ip_hourly != 1 else ''} this hour; showing the "
                        "template. Patients already explained by the LLM still show their LLM version.")
        return None

    def record(self, ip: str):
        self.used_today += 1
        self.by_ip[ip].append(time.time())


class State:
    """Everything the app needs, built once at startup."""

    def __init__(self, fetch_context: bool = True, budget: LLMBudget | None = None, public: bool = False):
        t0 = time.time()
        self.fetch_context, self.public = fetch_context, public
        self.budget = budget or LLMBudget(None, None)
        print("Loading cohort and features...", flush=True)
        self.cohort, _ = load_cohort()
        X, y, _ = build_features(self.cohort)
        self.split = split_data(X, y, self.cohort["patient_nbr"])
        print("Training the final LightGBM model (same seed as the notebooks)...", flush=True)
        self.model, _ = fit_lightgbm(self.split)
        p_val = self.model.predict_proba(self.split.X_val)[:, 1]
        self.p_test = self.model.predict_proba(self.split.X_test)[:, 1]
        tiers, _ = risk_tiers(p_val, self.p_test)
        self.tiers = np.asarray(tiers).astype(str)
        self.metrics = ranking_metrics(self.split.y_test, self.p_test)

        print("Building similar-patient and knowledge indexes...", flush=True)
        self.similar = SimilarPatients(self.split.X_train, self.split.y_train)
        self.retriever = KnowledgeRetriever(load_knowledge())

        print("Building follow-up context (holidays, weather, PM2.5)...", flush=True)
        self._refresh_context()

        test_raw = self.cohort.loc[self.split.X_test.index]
        x = self.split.X_test
        self.ids = test_raw["patient_nbr"].astype(int).to_numpy()
        self.row_of = {pid: i for i, pid in enumerate(self.ids)}
        self.patient_list = [
            {"patient_nbr": int(pid), "tier": tier, "probability": round(float(p), 6),
             "age": str(age), "gender": str(gender), "los": int(los), "inpatient": int(inp),
             "diag": str(diag), "discharge": str(dis), "readmitted": int(yy)}
            for pid, tier, p, age, gender, los, inp, diag, dis, yy in zip(
                self.ids, self.tiers, self.p_test, test_raw["age"], test_raw["gender"],
                x["time_in_hospital"], x["number_inpatient"], x["diag_1_group"], x["discharge_group"],
                self.split.y_test)
        ]
        self.patient_list_json = json.dumps(self.patient_list).encode()
        print(f"Ready in {time.time() - t0:.0f}s: {len(self.ids):,} test patients, "
              f"ROC-AUC {self.metrics['roc_auc']:.3f}.", flush=True)

    def _refresh_context(self):
        """Follow-up context depends on today's date, so a long-running server rebuilds it daily."""
        self.today = date.today()
        self.contexts = {t: build_context(t, self.today, fetch=self.fetch_context) for t in TIERS}
        self.cache: dict[tuple[int, str], dict] = {}

    def summary(self) -> dict:
        return {
            "n_patients": len(self.ids),
            "roc_auc": self.metrics["roc_auc"],
            "pr_auc": self.metrics["pr_auc"],
            "llm_available": has_llm_key(),
            "llm_model": GROQ_MODEL,
            "llm_remaining_today": self.budget.remaining_today(),
            "public": self.public,
            "discharge_date": self.today.isoformat(),
            "tier_counts": {t: int((self.tiers == t).sum()) for t in TIERS},
        }

    def explain_patient(self, pid: int, use_llm: bool, ip: str = "local") -> dict:
        if pid not in self.row_of:
            raise KeyError(pid)
        if date.today() != self.today:
            self._refresh_context()
        if use_llm and has_llm_key():
            if (pid, "llm") in self.cache:  # already explained by the LLM: free to show again
                return self.cache[(pid, "llm")]
            refusal = self.budget.check(ip)
            if refusal is None:
                result = self._build(pid, "llm")
                if result["backend"].startswith("llm"):
                    self.budget.record(ip)
                    self.cache[(pid, "llm")] = result
                return result
            return {**self._cached_template(pid), "note": refusal}
        return self._cached_template(pid)

    def _cached_template(self, pid: int) -> dict:
        if (pid, "template") not in self.cache:
            self.cache[(pid, "template")] = self._build(pid, "template")
        return self.cache[(pid, "template")]

    def _build(self, pid: int, backend: str) -> dict:
        i = self.row_of[pid]
        tier = str(self.tiers[i])
        row_index = self.split.X_test.index[i]
        g = build_grounding(pid, self.cohort.loc[row_index], self.split.X_test.iloc[[i]], self.model,
                            float(self.p_test[i]), tier, self.similar, self.retriever,
                            self.contexts[tier].as_facts())
        t0 = time.time()
        # A public server handles one request at a time, so never wait long on Groq's rate limit.
        e = explain(g, backend=backend, max_retries=2, max_wait=10, timeout=45) if backend == "llm" \
            else explain(g, backend="template")
        return {
            "patient_nbr": pid,
            "tier": tier,
            "probability": g.probability,
            "readmitted": int(self.split.y_test.iloc[i]),
            "patient_facts": g.patient_facts,
            "drivers": [{**d, "value": str(d["value"])} for d in g.drivers],
            "similar": g.similar,
            "context_facts": g.context_facts,
            "passages": [{"id": p.id, "title": p.title, "score": round(float(s), 3), "query": q,
                          "text": p.text} for p, s, q in g.passages],
            "explanation": e.text,
            "backend": e.backend,
            "cited": e.cited,
            "invalid_citations": e.invalid_citations,
            "note": e.note,
            "seconds": round(time.time() - t0, 1),
        }


class Handler(SimpleHTTPRequestHandler):
    state: State
    timeout = 20  # seconds; a slow or idle client can't hold the single-threaded server for long

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC), **kwargs)

    def log_message(self, fmt, *args):  # keep the console quiet except for API calls
        if "/api/" in str(args[0] if args else ""):
            super().log_message(fmt, *args)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; frame-ancestors *")
        super().end_headers()

    def list_directory(self, path):  # never list folders
        self.send_error(404)
        return None

    def client_ip(self) -> str:
        # Behind a proxy (Hugging Face Spaces) the proxy appends the visitor's address to X-Forwarded-For.
        # Take the last entry: earlier ones come from the visitor and could be faked to dodge the limit.
        forwarded = [part.strip() for part in self.headers.get("X-Forwarded-For", "").split(",") if part.strip()]
        return forwarded[-1] if forwarded else self.client_address[0]

    def _json(self, payload, status=200):
        body = payload if isinstance(payload, bytes) else json.dumps(payload, default=float).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/summary":
            return self._json(self.state.summary())
        if url.path == "/api/patients":
            return self._json(self.state.patient_list_json)
        if url.path.startswith("/api/patient/"):
            raw_id = url.path.rsplit("/", 1)[-1]
            use_llm = parse_qs(url.query).get("llm", ["1"])[0] == "1"
            try:
                pid = int(raw_id)
            except ValueError:
                return self._json({"error": "Patient IDs are whole numbers."}, 400)
            try:
                return self._json(self.state.explain_patient(pid, use_llm, self.client_ip()))
            except KeyError:
                return self._json({"error": f"Patient {pid} is not in the test set."}, 404)
        return super().do_GET()


def env_int(name: str, default: int | None) -> int | None:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--public", action="store_true", default=os.environ.get("PUBLIC") == "1",
                        help="listen on all interfaces and limit live LLM calls (env PUBLIC=1)")
    parser.add_argument("--host", default=os.environ.get("HOST"))
    parser.add_argument("--port", type=int, default=env_int("PORT", 8000))
    parser.add_argument("--offline", action="store_true", help="skip the live weather/PM2.5 forecast")
    args = parser.parse_args()

    if args.public:
        host = args.host or "0.0.0.0"
        budget = LLMBudget(env_int("LLM_DAILY_LIMIT", 40), env_int("LLM_PER_IP_HOURLY", 5))
    else:
        host = args.host or "127.0.0.1"
        budget = LLMBudget(env_int("LLM_DAILY_LIMIT", None), env_int("LLM_PER_IP_HOURLY", None))
    Handler.state = State(fetch_context=not args.offline, budget=budget, public=args.public)
    # Single-threaded on purpose: torch, FAISS and LightGBM (OpenMP) can deadlock when called from
    # worker threads, so every request runs on the main thread, one at a time.
    server = HTTPServer((host, args.port), Handler)
    limits = (f", LLM limits: {budget.daily}/day, {budget.per_ip_hourly}/hour per visitor"
              if args.public else "")
    print(f"Serving on http://{host}:{args.port}{limits}", flush=True)
    print(f"Open http://localhost:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
