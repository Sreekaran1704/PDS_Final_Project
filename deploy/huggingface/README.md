---
title: Diabetic Readmission Risk Explorer
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: cc-by-4.0
short_description: 30-day readmission risk with cited RAG explanations
---

# Diabetic 30-day readmission risk explorer

Browse 13,998 held-out patients from the UCI *Diabetes 130-US Hospitals (1999–2008)* dataset, ranked by a
LightGBM model's predicted risk of readmission within 30 days. Open any patient to see:
- an explanation grounded in their record, the model's SHAP drivers, similar past patients, follow-up
  context and sample hospital rules;
- citations for every claim, checked against the passages that were actually retrieved.

Live explanations come from `openai/gpt-oss-120b` on Groq's free tier. They're capped per day and per
visitor, and an offline template is used once the cap is reached.

Research demo from a course project. The hospital rules are samples, and nothing here is medical advice.
Source code and method: see the project's GitHub repository.

Data: Strack et al. (2014), UCI Machine Learning Repository, CC BY 4.0.
