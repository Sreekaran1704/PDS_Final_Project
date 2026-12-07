"""Retrieval-augmented explanations for individual risk predictions.

For one patient, the explainer gathers three kinds of grounding:

1. **Patient data:** the patient's own record, the model's predicted probability and risk tier,
   and the features that pushed this patient's prediction up or down (per-patient SHAP values
   from the final LightGBM model).
2. **Similar past patients:** the k most similar patients in the training set (nearest neighbours
   in feature space, FAISS index) and how often they were actually readmitted.
3. **Hospital rules and evidence:** passages from `knowledge/` (hospital follow-up protocols and
   published evidence), retrieved by meaning with a SentenceTransformer + FAISS index, using
   queries built from the patient's drivers and discharge context.

A free hosted open-weight model (OpenAI's gpt-oss-120b on Groq's free tier, no payment needed)
then writes a short explanation for the care team. It may only use these facts and must cite the
passage IDs it relies on; citations are checked afterwards. The key is read from GROQ_API_KEY,
which can be put in the repo's git-ignored `.env` file. Without a key, a template builds the
explanation from the same retrieved material, so everything also runs offline.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm  # noqa: F401  (must load before faiss, see below)
import faiss
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import REPO_ROOT
from .features import CATEGORICAL_COLS, NUMERIC_COLS

KNOWLEDGE_DIR = REPO_ROOT / "knowledge"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_env_file(path: Path = REPO_ROOT / ".env") -> None:
    """Read KEY=value lines from the repo's .env into the environment (existing variables win)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


load_env_file()

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
# Best model on Groq's free tier: Groq's flagship production model (120B open-weight, by OpenAI).
# Free tier limits: 30 requests/min, 8K tokens/min, 200K tokens/day.
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
# Any mention of a passage ID counts as a citation, whatever brackets or hyphen the model used
# (LLMs often write (HP‑06) with a non-breaking hyphen, or 【EV-10】).
CITATION_ANY = re.compile(r"\b(HP|EV)\s?[-‐‑‒–—]\s?(\d{2})\b")
CITATION = re.compile(r"\[((?:HP|EV)-\d{2})\]")  # the normalized form, after normalize_citations()


def normalize_citations(text: str) -> str:
    """Rewrite every passage-ID mention as [HP-06], so citations look the same and can be checked."""
    text = re.sub(r"[‐‑]", "-", text)  # non-breaking / Unicode hyphens inside words
    text = CITATION_ANY.sub(lambda m: f"[{m.group(1)}-{m.group(2)}]", text)
    text = re.sub(r"[\[\(【]\s*((?:\[(?:HP|EV)-\d{2}\]\s*[,;]?\s*)+)[\]\)】]",
                  lambda m: " ".join(re.findall(r"\[(?:HP|EV)-\d{2}\]", m.group(1))), text)
    return re.sub(r"\[\[((?:HP|EV)-\d{2})\]\]", r"[\1]", text)

# On macOS, faiss-cpu and LightGBM ship different OpenMP runtimes; letting both run threaded in
# one process crashes or hangs. The indexes here are tiny, so FAISS runs single-threaded.
faiss.omp_set_num_threads(1)

FEATURE_LABELS = {
    "age": "age", "time_in_hospital": "length of stay (days)",
    "num_lab_procedures": "number of lab tests", "num_procedures": "number of procedures",
    "num_medications": "number of medications", "number_diagnoses": "number of diagnoses",
    "number_outpatient": "outpatient visits in past year", "number_emergency": "emergency visits in past year",
    "number_inpatient": "inpatient admissions in past year", "prior_visits_total": "total prior visits",
    "n_diabetes_drugs": "number of diabetes drugs", "n_drug_dose_changes": "diabetes drug dose changes",
    "a1c_tested": "HbA1c measured", "a1c_high": "HbA1c above 7%", "glucose_tested": "glucose measured",
    "glucose_high": "glucose above 200 mg/dL", "med_change": "diabetes medication changed",
    "on_diabetes_med": "on diabetes medication", "admission_type": "admission type",
    "discharge_group": "discharge destination", "admission_source": "admission source",
    "specialty": "admitting specialty", "diag_1_group": "primary diagnosis group",
    "diag_2_group": "secondary diagnosis group", "diag_3_group": "third diagnosis group",
}


# ---------------------------------------------------------------- knowledge base

@dataclass
class Passage:
    id: str
    title: str
    text: str
    source: str

    def render(self) -> str:
        return f"[{self.id}] {self.title}\n{self.text}"


def load_knowledge(directory: Path = KNOWLEDGE_DIR) -> list[Passage]:
    """Split each markdown file into passages at '## [ID] Title' headings."""
    passages = []
    for path in sorted(directory.glob("*.md")):
        for block in re.split(r"^## ", path.read_text(), flags=re.M)[1:]:
            header, _, body = block.partition("\n")
            match = re.match(r"\[([A-Z]+-\d{2})\]\s*(.+)", header.strip())
            if match:
                passages.append(Passage(match.group(1), match.group(2).strip(),
                                        " ".join(body.split()), path.name))
    return passages


class KnowledgeRetriever:
    """Semantic search over the passages: SentenceTransformer embeddings in a FAISS index."""

    def __init__(self, passages: list[Passage], model_name: str = EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer

        self.passages = passages
        self.encoder = SentenceTransformer(model_name)
        emb = self._encode([f"{p.title}. {p.text}" for p in passages])
        self.index = faiss.IndexFlatIP(emb.shape[1])  # inner product on unit vectors = cosine
        self.index.add(emb)

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.encoder.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype("float32")

    def search(self, query: str, k: int = 3) -> list[tuple[Passage, float]]:
        scores, idx = self.index.search(self._encode([query]), k)
        return [(self.passages[i], float(s)) for i, s in zip(idx[0], scores[0])]


# ---------------------------------------------------------------- similar patients

class SimilarPatients:
    """Nearest neighbours among training patients (standardized numbers + one-hot categories)."""

    def __init__(self, X_train: pd.DataFrame, y_train: pd.Series):
        self.pre = ColumnTransformer([
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
        ]).fit(X_train)
        vectors = self.pre.transform(X_train).astype("float32")
        self.index = faiss.IndexFlatL2(vectors.shape[1])
        self.index.add(vectors)
        self.y = y_train.to_numpy()

    def query(self, x_row: pd.DataFrame, k: int = 50) -> dict:
        _, idx = self.index.search(self.pre.transform(x_row).astype("float32"), k)
        outcomes = self.y[idx[0]]
        return {"k": k, "readmitted": int(outcomes.sum()), "rate": float(outcomes.mean())}


# ---------------------------------------------------------------- per-patient drivers

def patient_drivers(model, x_row: pd.DataFrame, top: int = 5) -> list[dict]:
    """Features with the largest per-patient SHAP contributions (LightGBM's built-in TreeSHAP)."""
    contrib = model.predict(x_row, pred_contrib=True)[0][:-1]
    order = np.argsort(-np.abs(contrib))[:top]
    out = []
    for i in order:
        col = x_row.columns[i]
        value = x_row.iloc[0, i]
        out.append({
            "feature": col,
            "label": FEATURE_LABELS.get(col, col),
            "value": value.item() if hasattr(value, "item") else value,
            "contribution": float(contrib[i]),
            "direction": "raises risk" if contrib[i] > 0 else "lowers risk",
        })
    return out


# ---------------------------------------------------------------- assembling the grounding

@dataclass
class Grounding:
    patient_id: int
    probability: float
    tier: str
    patient_facts: list[str]
    drivers: list[dict]
    similar: dict
    context_facts: list[str]
    passages: list[tuple[Passage, float, str]] = field(default_factory=list)  # passage, score, query
    best_match_ids: set[str] = field(default_factory=set)  # passages that were a query's top hit

    def passage_ids(self) -> set[str]:
        return {p.id for p, _, _ in self.passages}


def describe_patient(raw: pd.Series, x: pd.Series) -> list[str]:
    a1c = raw["A1Cresult"] if pd.notna(raw["A1Cresult"]) else "not measured"
    glu = raw["max_glu_serum"] if pd.notna(raw["max_glu_serum"]) else "not measured"
    from .features import ALL_DRUGS
    changed = [d for d in ALL_DRUGS if raw[d] in ("Up", "Down")]
    active = [d for d in ALL_DRUGS if raw[d] != "No"]
    return [
        f"Age band {raw['age']}, {raw['gender']}.",
        f"Admission type: {x['admission_type']}; admitted via {x['admission_source']}; specialty: {x['specialty']}.",
        f"Length of stay: {int(x['time_in_hospital'])} days; {int(x['number_diagnoses'])} diagnoses recorded; "
        f"primary diagnosis group: {x['diag_1_group']}.",
        f"Past year: {int(x['number_inpatient'])} inpatient admissions, {int(x['number_emergency'])} emergency "
        f"visits, {int(x['number_outpatient'])} outpatient visits.",
        f"Discharge destination: {x['discharge_group']}.",
        f"HbA1c result: {a1c}; maximum glucose: {glu}.",
        f"Diabetes drugs: {', '.join(active) if active else 'none'}; dose increased or decreased during stay: "
        f"{', '.join(changed) if changed else 'none'}.",
        "Diabetes medication change recorded during stay (a drug started, stopped, switched or re-dosed): "
        f"{'yes' if raw['change'] == 'Ch' else 'no'}.",
    ]


def retrieval_queries(x: pd.Series, tier: str, context_facts: list[str]) -> list[str]:
    """Turn the patient's situation into search queries for the knowledge base."""
    q = [f"follow-up plan for a {tier} risk tier patient",
         "how staff should use the readmission risk model and clinical judgment"]
    if x["number_inpatient"] > 0:
        q.append("patient with prior inpatient hospital admissions in the past year")
    if x["discharge_group"] in ("Post-acute care", "Hospital transfer"):
        q.append("patient discharged to a skilled nursing facility or another hospital")
    if x["discharge_group"] == "Home health":
        q.append("patient discharged home with home health services")
    if x["discharge_group"] == "Left against advice":
        q.append("patient left against medical advice")
    if x["a1c_tested"] == 0:
        q.append("HbA1c was not measured during the hospital stay")
    if x["a1c_high"] or x["glucose_high"]:
        q.append("high HbA1c or very high blood glucose during the stay")
    if x["med_change"] or x["n_drug_dose_changes"] > 0:
        q.append("diabetes medication changed during the stay, risk of low blood sugar")
    if x["time_in_hospital"] >= 7:
        q.append("long hospital length of stay of a week or more")
    if x["age"] >= 75:
        q.append("older age and readmission risk")
    text = " ".join(context_facts)
    if "holiday(s) inside" in text:
        q.append("public holiday falls inside the follow-up window")
    if "forecast on" in text and ("precipitation" in text or "snow" in text or "heat" in text or "cold" in text):
        q.append("severe weather forecast on the day of a home visit")
    if "PM2.5 forecast above" in text:
        q.append("poor air quality PM2.5 for patients with heart or lung disease")
    return q


def build_grounding(patient_id, raw_row, x_row, model, probability, tier, similar, retriever,
                    context_facts, per_query: int = 2, max_passages: int = 10,
                    min_score: float = 0.45) -> Grounding:
    """Retrieve passages for every query, keeping only matches at least `min_score` similar.

    Two passes so the cap never squeezes out a patient-specific rule: first every query's best
    match, then second-best matches while room remains.
    """
    x = x_row.iloc[0]
    g = Grounding(patient_id, probability, tier, describe_patient(raw_row, x),
                  patient_drivers(model, x_row), similar.query(x_row), context_facts)
    results = [(q, retriever.search(q, k=per_query)) for q in retrieval_queries(x, tier, context_facts)]
    seen = set()
    for rank in range(per_query):
        for query, hits in results:
            if rank >= len(hits):
                continue
            passage, score = hits[rank]
            if score < min_score:
                continue
            if rank == 0:
                g.best_match_ids.add(passage.id)
            if passage.id not in seen and (rank == 0 or len(seen) < max_passages):
                seen.add(passage.id)
                g.passages.append((passage, score, query))
    return g


# ---------------------------------------------------------------- generation

SYSTEM_PROMPT = """You write short readmission-risk explanations for a hospital care-transitions team.

You are given one patient's data, the output of a validated risk model, outcomes for similar past patients, discharge context, and numbered passages from the hospital's protocols (HP-xx) and published evidence (EV-xx).

Rules:
- Use only the information provided. Do not add clinical facts, drugs, rules or numbers that are not in it.
- After every statement that relies on a passage, cite it in square brackets with a plain hyphen, exactly like [HP-02] or [EV-01] (one ID per bracket). Cite only passage IDs that appear in the input.
- Describe model drivers as associations the model learned, not as causes.
- Compare the similar-patient readmission rate with the model's probability: say whether it is about the same, clearly higher or clearly lower, and don't call a clearly different rate supporting evidence.
- Recommend only follow-up actions that a cited hospital protocol (HP-xx) supports, and only when the patient's data or discharge context meets that protocol's condition. Some passages are retrieved but do not apply to this patient; ignore those.
- Do apply every retrieved protocol whose condition is met, including holiday, weather and air-quality rules when the discharge context reports them.
- State the follow-up timing from the protocol for this patient's tier.
- The audience is clinical staff. Be plain and specific. No preamble.

Format, at most 220 words:
**Why this patient is {tier} risk** — 2 to 4 bullets.
**Recommended follow-up** — 2 to 5 bullets, each citing an HP passage.
**Caveat** — one sentence on the model's limits."""


def render_grounding(g: Grounding) -> str:
    drivers = "\n".join(
        f"- {d['label']} = {d['value']} ({d['direction']}, SHAP {d['contribution']:+.2f})" for d in g.drivers)
    passages = "\n\n".join(p.render() for p, _, _ in g.passages)
    return (
        f"<patient_data>\n" + "\n".join(f"- {f}" for f in g.patient_facts) + "\n</patient_data>\n\n"
        f"<model_output>\nPredicted probability of readmission within 30 days: {g.probability:.1%}\n"
        f"Risk tier: {g.tier}\nLargest per-patient drivers (SHAP, log-odds):\n{drivers}\n"
        f"Model test-set performance: ROC-AUC about 0.65 (modest discrimination).\n</model_output>\n\n"
        f"<similar_past_patients>\nOf the {g.similar['k']} most similar training patients, "
        f"{g.similar['readmitted']} ({g.similar['rate']:.0%}) were readmitted within 30 days.\n"
        f"</similar_past_patients>\n\n"
        f"<discharge_context>\n" + "\n".join(f"- {f}" for f in g.context_facts) + "\n</discharge_context>\n\n"
        f"<passages>\n{passages}\n</passages>"
    )


def has_llm_key() -> bool:
    return bool(os.environ.get("GROQ_API_KEY"))


def explain_with_llm(g: Grounding, max_retries: int = 6, max_wait: float = float("inf"),
                     timeout: float = 60) -> str:
    """Call the free Groq API (OpenAI-compatible chat endpoint). On the free tier's rate limit
    (HTTP 429) it waits for the time the server asks for, then retries. If the server asks for a
    wait longer than `max_wait` seconds (e.g. the daily limit is used up), it gives up at once."""
    import requests

    body = {
        "model": GROQ_MODEL,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT.replace("{tier}", g.tier)},
                     {"role": "user", "content": render_grounding(g)}],
        "temperature": 0,
    }
    if GROQ_MODEL.startswith("openai/gpt-oss"):
        # gpt-oss always reasons: medium effort checks which rules apply; the reasoning itself is
        # left out of the reply, but counts toward max_completion_tokens.
        body.update(reasoning_effort="medium", include_reasoning=False, max_completion_tokens=3000)
    elif GROQ_MODEL.startswith("qwen/"):
        body.update(reasoning_effort="none", max_completion_tokens=700)
    else:
        body.update(max_completion_tokens=3000)
    headers = {"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}
    for attempt in range(max_retries):
        resp = requests.post(GROQ_URL, json=body, headers=headers, timeout=timeout)
        if resp.status_code == 429:
            wait = float(resp.headers.get("retry-after", 2 ** attempt)) + 0.5
            if wait > max_wait:
                raise RuntimeError(f"Groq rate limit: retry in {wait:.0f}s")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"] or ""
        return normalize_citations(re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip())
    raise RuntimeError("Groq rate limit still exceeded after retries")


def explain_with_template(g: Grounding) -> str:
    """Deterministic fallback built only from the same retrieved material."""
    why = []
    for d in [d for d in g.drivers if d["contribution"] > 0][:3]:
        why.append(f"- {d['label'].capitalize()} = {d['value']} {d['direction']} for this patient.")
    if not why:
        why.append("- No single feature raises this patient's risk much; the tier reflects many small factors.")
    rate, p = g.similar["rate"], g.probability
    comparison = ("in line with the model's estimate" if abs(rate - p) <= 0.05
                  else "lower than the model's estimate" if rate < p else "higher than the model's estimate")
    why.append(f"- Of the {g.similar['k']} most similar past patients, {rate:.0%} were readmitted within "
               f"30 days ({comparison} of {p:.0%}).")
    # The template can't judge whether a rule applies, so it uses only each query's best match.
    best = [p for p, _, _ in g.passages if p.id in g.best_match_ids]
    evidence = [p for p in best if p.id.startswith("EV")]
    if evidence:
        why.append(f"- Relevant evidence: {evidence[0].title.lower()} [{evidence[0].id}].")
    actions = []
    for p in best:
        if p.id == "HP-01":  # state only the line for this patient's tier
            line = next((s for s in re.split(r"(?<=\.)\s+", p.text) if s.startswith(f"{g.tier}:")), None)
            if line:
                actions.append(f"- {line} [HP-01]")
        elif p.id.startswith("HP") and p.id != "HP-13":
            actions.append(f"- {p.text.split('. ')[0].rstrip('.')}. [{p.id}]")
    return "\n".join([f"**Why this patient is {g.tier} risk**", *why, "",
                      "**Recommended follow-up**", *(actions or ["- Follow the standard plan for this tier."]), "",
                      "**Caveat**", "- The model ranks risk only modestly well (ROC-AUC about 0.65) and "
                      "supports, not replaces, clinical judgment. [HP-13]"
                      if "HP-13" in g.passage_ids() else
                      "- The model ranks risk only modestly well (ROC-AUC about 0.65)."])


@dataclass
class Explanation:
    text: str
    backend: str
    cited: list[str]
    invalid_citations: list[str]
    note: str = ""


def explain(g: Grounding, backend: str = "auto", **llm_options) -> Explanation:
    """backend: 'llm' (free Groq-hosted model), 'template', or 'auto' (LLM when GROQ_API_KEY is set).
    llm_options (max_retries, max_wait, timeout) are passed to explain_with_llm."""
    note = ""
    use_llm = backend == "llm" or (backend == "auto" and has_llm_key())
    if use_llm:
        try:
            text, used = explain_with_llm(g, **llm_options), f"llm ({GROQ_MODEL})"
        except Exception as err:  # fall back rather than lose the explanation
            text, used = explain_with_template(g), "template"
            note = f"LLM unavailable ({type(err).__name__}); used the template."
    else:
        text, used = explain_with_template(g), "template"
        if backend == "auto":
            note = "No GROQ_API_KEY set; used the template."
    cited = sorted(set(CITATION.findall(text)))
    invalid = sorted(set(cited) - g.passage_ids())
    return Explanation(text, used, cited, invalid, note)
