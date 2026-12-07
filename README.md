# Predicting 30-Day Readmission for Diabetic Patients

Which diabetic patients are most likely to come back to hospital within 30 days of discharge? This project
builds and evaluates models that rank patients by readmission risk, so follow-up care can go to the patients
who need it most.

**Data:** [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
(UCI Machine Learning Repository, CC BY 4.0). 101,766 inpatient encounters with demographics, diagnoses,
lab tests, medications and prior hospital use.

📊 [Poster](Poster/PDS_Submit_Poster.pdf) · 🎥 [Video walkthrough](https://youtu.be/IVCbtPgs8-U) ·
📓 [Model notebook](Notebooks/01_readmission_model.ipynb) ·
📓 [Context + RAG explanations notebook](Notebooks/02_context_and_rag_explanations.ipynb)

## Results (held-out test set, 13,998 patients)

| Model | ROC-AUC | PR-AUC | Brier | Recall* | Precision* |
|---|---|---|---|---|---|
| **LightGBM** | **0.652** | **0.168** | **0.079** | 0.71 | 0.12 |
| Logistic regression | 0.643 | 0.152 | 0.231† | 0.74 | 0.12 |
| LACE-style baseline | 0.563 | 0.106 | – | – | – |
| Random guess | 0.500 | 0.090 | – | – | – |

\* At a threshold chosen on the validation set to maximize F2 (recall counts twice as much as precision).
† Logistic regression uses balanced class weights, which deliberately inflate its probabilities.

**Risk tiers (LightGBM):** the top 10% of patients by predicted risk are readmitted at 19.8%, against 6.6% in
the bottom 70%. The top 30% account for about half of all readmissions.

![ROC, precision-recall and calibration curves](reports/figures/roc_pr_calibration.png)

### What the results mean
- The signal is real but modest. An AUC of about 0.65 matches published work on this dataset for 30-day
  readmission. The model is useful for **prioritizing** follow-up, not for confidently predicting individuals.
- The strongest drivers are discharge destination, primary diagnosis, prior inpatient visits, age and
  length of stay ([feature importance](reports/figures/feature_importance.png)).
- Performance is similar across race and gender. Older patients are flagged much more often, and the model
  catches only about half of the readmissions among patients under 60. See section 7 of the notebook.

## RAG explanations and discharge context

[Notebook 02](Notebooks/02_context_and_rag_explanations.ipynb) adds an explanation layer on top of the
final LightGBM model. For each patient, it gathers grounding from four sources:

- **The patient's data:** the record itself, plus the model's probability, risk tier and per-patient
  SHAP drivers.
- **Similar past patients:** how often the 50 most similar training patients were readmitted (FAISS
  nearest neighbours).
- **Hospital rules and evidence:** passages retrieved from [`knowledge/`](knowledge), using queries built
  from the patient's situation (SentenceTransformer `all-MiniLM-L6-v2` + FAISS).
- **Follow-up context:** public holidays, weather and PM2.5 forecasts inside the patient's follow-up
  window (Open-Meteo).

A **free** open-weight model then writes a short explanation for the care team. It's OpenAI's
`openai/gpt-oss-120b`, Groq's flagship production model, on [Groq's free tier](https://console.groq.com),
which needs no payment details. You can switch models with `GROQ_MODEL` in `.env`.
The model may only use this material and must cite the passage IDs (`[HP-02]`, `[EV-01]`) it relies on,
and every citation is checked against what was actually retrieved. Without a `GROQ_API_KEY`, a template
builds the explanation from the same retrieved passages, fully offline. To save free-tier quota, the
notebook calls the LLM for **one patient you pick by `patient_nbr`** (section C6); the tier examples and
the 100-patient citation check use the template.

| Check (notebook 02) | Result |
|---|---|
| Retrieval finds the right passage (14 test queries) | hit@1 = 100% |
| Similar-patient readmission rate vs model probability (600 test patients) | Spearman 0.53 |
| Explanations citing a passage that wasn't retrieved (100 test patients) | 0% |
| Weather + holidays as risk features (**simulated dates**) | ROC-AUC change −0.002 (no effect) |

**About context data:** the dataset has no dates, so weather and holidays can't be tested as risk
predictors. Notebook 02 demonstrates that test on clearly labelled simulated dates and finds no effect,
as expected. Context is used for real in follow-up planning: for example, a holiday inside the follow-up
window moves the call earlier (rule HP-09).

**About the knowledge base:**
- `knowledge/hospital_protocols.md` contains **sample protocols written for this project**, not clinical
  guidance. A hospital would replace it with its own policies.
- `knowledge/clinical_evidence.md` contains short summaries of published studies, each with its source.

## Web app: explore patients

A small local web page lists all 13,998 test-set patients with their IDs, risk tier and model probability.
You can filter, sort and page through them. Click a patient, or type a `patient_nbr`, to see:
- their explanation, with clickable citations;
- the citation check;
- SHAP drivers;
- similar-patient readmission rate;
- patient record and follow-up context;
- the retrieved hospital rules and evidence.

```bash
.venv/bin/python app/server.py          # then open http://localhost:8000
```

- Startup rebuilds the final model (same seed as the notebooks) and takes about 20 seconds.
- With "Use free LLM" ticked, each patient you open makes **one** Groq call (about 3 seconds), and the
  result is cached for the session. Untick it, or run without a key, to use the offline template.
- `--offline` skips the live weather/PM2.5 forecast.
- Locally, the server only listens on `127.0.0.1`. It uses just Python's standard library, so there's
  nothing extra to install.

### Put it online for free (Hugging Face Space)

The `deploy/huggingface/` folder runs the same app as a public
[Hugging Face Space](https://huggingface.co/docs/hub/spaces-sdks-docker). It uses the Docker SDK on free
CPU hardware.

1. Create a free account at [huggingface.co](https://huggingface.co/join). Then make an access token with
   write access at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
2. Install the Hugging Face CLI and sign in:
   ```bash
   pip install -U huggingface_hub
   hf auth login
   ```
3. Create the Space at [huggingface.co/new-space](https://huggingface.co/new-space). Name it, for example,
   `readmission-explorer`, choose **Docker → Blank** and the free **CPU basic** hardware, and make it
   public.
4. Assemble the Space files and upload them. The script copies only the app, code, knowledge base, data
   and Docker setup into `build/hf-space`, and refuses to run if a `.env` file would be included.
   ```bash
   bash deploy/huggingface/build_space.sh
   hf upload <your-username>/readmission-explorer build/hf-space . --repo-type space
   ```
5. In the Space, open **Settings → Variables and secrets → New secret**. Add `GROQ_API_KEY` with your
   key. Never put the key in the uploaded files.
6. The Space builds in a few minutes and then starts at
   `https://huggingface.co/spaces/<your-username>/readmission-explorer`. Startup trains the model, which
   takes about a minute.

In public mode (`--public`, set by the Dockerfile), the live LLM is capped to protect your free Groq quota:
- 40 calls a day in total (Groq's free tier allows about 200K tokens a day, and one explanation uses
  about 3–4K);
- 5 calls an hour per visitor.

Patients already explained are cached and shared at no cost. Past the cap, visitors get the offline
template. You can change the caps with the Space variables `LLM_DAILY_LIMIT` and `LLM_PER_IP_HOURLY`.
To update the Space later, rerun step 4's build and upload commands.

## Method

1. **Cohort:** exclude encounters ending in death or hospice (2,423), then keep each patient's first
   encounter (69,990 patients, 9.0% readmitted within 30 days).
2. **Features:** grouped admission, discharge and diagnosis codes (ICD-9 groups from Strack et al., 2014),
   prior-visit counts, lab-test flags that keep "not tested" separate from "normal", and medication counts
   and states. Race, gender and payer are not model inputs; race and gender are used only for the fairness check.
3. **Split:** 60/20/20 train/validation/test, stratified. Every patient is in exactly one split.
4. **Models:** a LACE-style rule baseline; logistic regression (one-hot encoding, cross-validated
   regularization); LightGBM (native categorical features, early stopping on validation).
5. **Evaluation:** ROC-AUC, PR-AUC, Brier score and calibration; a threshold and risk tiers chosen on
   validation; test set used once; per-group metrics; SHAP feature contributions.

### Changes from the original course submission
The original notebook (`Notebooks/PDS Project (1).ipynb`, kept for reference) reported higher accuracy, but
that came from issues this version fixes:
- **Repeated patients:** the same patient appeared in both train and test.
- **Deaths and hospice:** patients who died or went to hospice were counted as "not readmitted".
- **Synthetic environmental data:** discharge dates, weather and air quality were made up, since the
  dataset has no dates. PM2.5 was random noise.
- **Test-set tuning:** early stopping used the test set.
- **Misleading metrics:** results were headlined with accuracy, on a label where predicting "no" for
  everyone is already 91% accurate.
- **Encoding:** unordered categories were label-encoded as numbers.
- **Evaluation bugs:** AUC and PR curves were computed from 0/1 predictions, and the risk table merged
  predictions onto the wrong rows.

## Project structure

```
Data/diabetic_data.csv          raw dataset (UCI)
Data/external/                  cached Kansas City daily weather 2015–2024 (Open-Meteo archive)
Notebooks/01_readmission_model.ipynb            model and evaluation (start here)
Notebooks/02_context_and_rag_explanations.ipynb context simulation, follow-up context, RAG explanations
Notebooks/PDS Project (1).ipynb                 original course notebook, kept for reference
knowledge/
    hospital_protocols.md   sample follow-up rules (HP-xx)
    clinical_evidence.md    published evidence summaries (EV-xx)
app/server.py                   local web app (patient list + per-patient explanation)
app/static/                     its page, script and styles
deploy/huggingface/             Dockerfile, Space card and build script for a public Hugging Face Space
src/readmission/
    data.py        loading and cohort rules
    features.py    feature engineering
    modeling.py    split, baseline, logistic regression, LightGBM
    evaluation.py  metrics, threshold choice, risk tiers, subgroup report
    context.py     holidays, weather and PM2.5 for follow-up windows; simulation helpers
    explain.py     knowledge retrieval, similar patients, SHAP drivers, free-LLM/template explanations
tests/             pytest checks for the cohort, features, split, context and RAG
reports/           saved metrics and figures
```

## Reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
jupyter nbconvert --to notebook --execute --inplace Notebooks/01_readmission_model.ipynb
jupyter nbconvert --to notebook --execute --inplace Notebooks/02_context_and_rag_explanations.ipynb
```

Notebook 01 runs in under a minute on a laptop, and all randomness is seeded. Notebook 02 has these
requirements:
- **Internet on first run**, to download the embedding model and weather data.
- **LLM explanations (free):**
  1. Create a free API key at [console.groq.com/keys](https://console.groq.com/keys).
  2. Copy `.env.example` to `.env` and paste the key after `GROQ_API_KEY=`. `.env` is git-ignored, and
     the code loads it automatically.

  The LLM is called only for the patient you choose: set `PATIENT_ID` in section C6 (one call, a few
  seconds). The tier examples and the citation check use the offline template. Without a key, C6 uses the
  template too, so every run is still reproducible.
- **Live context:** the follow-up-context section uses live forecasts, so its output changes with the
  day it's run.

## Limitations
- The data comes from 1999–2008 US hospitals, and care practices have changed since.
- There are no dates, outpatient follow-up data or socioeconomic data.
- The LACE-style baseline is approximate because the dataset has no Charlson comorbidity index.
- The follow-up actions attached to each risk tier are illustrative and haven't been validated clinically.
- The hospital protocols in `knowledge/` are samples. Explanations describe what the model learned, not
  causes, and should be reviewed by clinicians.
- With the LLM on, patient facts are sent to Groq. That's fine for this public, de-identified dataset, but
  real patient data would need a hospital-approved service or a locally run model.

## Reference
Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000
Clinical Database Patient Records.* BioMed Research International, 781670.
