"""Feature engineering.

Every mapping here is a fixed rule (not learned from the data), so it can be applied to the
whole cohort before splitting without leaking test information into training.

Race, gender and payer are deliberately NOT model inputs. Race and gender are kept in a
separate `audit` frame so model performance can be compared across groups.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TARGET

AGE_MIDPOINT = {f"[{lo}-{lo + 10})": lo + 5 for lo in range(0, 100, 10)}

ADMISSION_TYPE = {1: "Emergency", 2: "Urgent", 3: "Elective", 7: "Trauma"}

DISCHARGE_GROUP = {
    1: "Home",
    6: "Home health", 8: "Home health",
    3: "Post-acute care", 4: "Post-acute care", 15: "Post-acute care", 22: "Post-acute care",
    24: "Post-acute care",
    2: "Hospital transfer", 5: "Hospital transfer", 9: "Hospital transfer", 23: "Hospital transfer",
    27: "Hospital transfer", 28: "Hospital transfer", 29: "Hospital transfer", 30: "Hospital transfer",
    7: "Left against advice",
}

ADMISSION_SOURCE_GROUP = {
    1: "Referral", 2: "Referral", 3: "Referral",
    7: "Emergency room",
    4: "Transfer", 5: "Transfer", 6: "Transfer", 10: "Transfer", 18: "Transfer", 19: "Transfer",
    22: "Transfer", 25: "Transfer", 26: "Transfer",
}

# The most common specialties keep their own level; the long tail becomes "Other".
COMMON_SPECIALTIES = {
    "InternalMedicine", "Emergency/Trauma", "Family/GeneralPractice", "Cardiology",
    "Surgery-General", "Nephrology", "Orthopedics", "Orthopedics-Reconstructive",
    "Radiologist", "Pulmonology", "Psychiatry", "Urology", "ObstetricsandGynecology",
    "Surgery-Cardiovascular/Thoracic", "Gastroenterology",
}

# Diabetes drugs given to enough patients to be worth their own column.
MAIN_DRUGS = ["metformin", "insulin", "glipizide", "glyburide", "pioglitazone",
              "rosiglitazone", "glimepiride"]
ALL_DRUGS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
    "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "examide", "citoglipton", "insulin",
    "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone",
]

NUMERIC_COLS = [
    "age", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_diagnoses", "number_outpatient", "number_emergency", "number_inpatient",
    "prior_visits_total", "n_diabetes_drugs", "n_drug_dose_changes",
    "a1c_tested", "a1c_high", "glucose_tested", "glucose_high", "med_change", "on_diabetes_med",
]
CATEGORICAL_COLS = [
    "admission_type", "discharge_group", "admission_source", "specialty",
    "diag_1_group", "diag_2_group", "diag_3_group", *MAIN_DRUGS,
]
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS
AUDIT_COLS = ["race", "gender", "age_band"]


def icd9_group(code) -> str:
    """Map an ICD-9 code to the disease groups used by Strack et al. (2014)."""
    if pd.isna(code):
        return "Missing"
    code = str(code).strip()
    if code.startswith(("V", "E")):
        return "Other"
    try:
        value = float(code)
    except ValueError:
        return "Other"
    if 250 <= value < 251:
        return "Diabetes"
    if 390 <= value <= 459 or int(value) == 785:
        return "Circulatory"
    if 460 <= value <= 519 or int(value) == 786:
        return "Respiratory"
    if 520 <= value <= 579 or int(value) == 787:
        return "Digestive"
    if 800 <= value <= 999:
        return "Injury"
    if 710 <= value <= 739:
        return "Musculoskeletal"
    if 580 <= value <= 629 or int(value) == 788:
        return "Genitourinary"
    if 140 <= value <= 239:
        return "Neoplasms"
    return "Other"


def build_features(cohort: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return (X, y, audit). Rows stay aligned with `cohort` (same index)."""
    df = cohort
    X = pd.DataFrame(index=df.index)

    X["age"] = df["age"].map(AGE_MIDPOINT)
    for col in ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                "number_diagnoses", "number_outpatient", "number_emergency", "number_inpatient"]:
        X[col] = df[col]
    X["prior_visits_total"] = df[["number_outpatient", "number_emergency", "number_inpatient"]].sum(axis=1)

    # Lab results: "not measured" is kept separate from "normal" instead of sharing a 0 code.
    X["a1c_tested"] = df["A1Cresult"].notna().astype(int)
    X["a1c_high"] = df["A1Cresult"].isin([">7", ">8"]).astype(int)
    X["glucose_tested"] = df["max_glu_serum"].notna().astype(int)
    X["glucose_high"] = df["max_glu_serum"].isin([">200", ">300"]).astype(int)

    drugs = df[ALL_DRUGS]
    X["n_diabetes_drugs"] = (drugs != "No").sum(axis=1)
    X["n_drug_dose_changes"] = drugs.isin(["Up", "Down"]).sum(axis=1)
    X["med_change"] = (df["change"] == "Ch").astype(int)
    X["on_diabetes_med"] = (df["diabetesMed"] == "Yes").astype(int)

    X["admission_type"] = df["admission_type_id"].map(ADMISSION_TYPE).fillna("Other/Unknown")
    X["discharge_group"] = df["discharge_disposition_id"].map(DISCHARGE_GROUP).fillna("Other/Unknown")
    X["admission_source"] = df["admission_source_id"].map(ADMISSION_SOURCE_GROUP).fillna("Other/Unknown")
    spec = df["medical_specialty"]
    X["specialty"] = np.where(spec.isna(), "Unknown", np.where(spec.isin(COMMON_SPECIALTIES), spec, "Other"))
    for i in (1, 2, 3):
        X[f"diag_{i}_group"] = df[f"diag_{i}"].map(icd9_group)
    for drug in MAIN_DRUGS:
        X[drug] = df[drug]  # No / Steady / Up / Down

    for col in CATEGORICAL_COLS:
        X[col] = X[col].astype("category")

    y = df[TARGET].astype(int)
    audit = pd.DataFrame({
        "race": df["race"].fillna("Unknown"),
        "gender": df["gender"],
        "age_band": pd.cut(X["age"], [0, 40, 60, 80, 100], right=False,
                           labels=["<40", "40-59", "60-79", "80+"]),
    }, index=df.index)
    return X[FEATURE_COLS], y, audit
