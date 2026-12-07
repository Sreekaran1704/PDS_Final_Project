"""Loading the raw data and building the study cohort.

Cohort rules (following Strack et al., 2014, who published this dataset):
  1. Drop encounters that ended in death or hospice: those patients cannot be readmitted,
     so counting them as "not readmitted" would bias the label.
  2. Keep only each patient's first encounter. Many patients appear several times; if the
     same person is in both the training and the test set, test scores are inflated.
  3. Target: readmitted within 30 days ("<30") = 1, otherwise 0.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = REPO_ROOT / "Data" / "diabetic_data.csv"

# discharge_disposition_id values meaning the patient died or went to hospice
EXPIRED_OR_HOSPICE_IDS = {11, 13, 14, 19, 20, 21}

TARGET = "readmitted_30"


def load_raw(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Read the CSV and turn the dataset's '?' placeholders into NaN."""
    df = pd.read_csv(path, na_values="?", low_memory=False)
    return df


def build_cohort(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the cohort rules. Returns (cohort, flow) where flow documents each step's row count."""
    steps = [("All encounters", len(raw), raw["patient_nbr"].nunique())]

    df = raw[~raw["discharge_disposition_id"].isin(EXPIRED_OR_HOSPICE_IDS)]
    steps.append(("Excluding death / hospice discharges", len(df), df["patient_nbr"].nunique()))

    # encounter_id increases over time, so the smallest id is the patient's first encounter
    df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
    steps.append(("First encounter per patient", len(df), df["patient_nbr"].nunique()))

    df = df.reset_index(drop=True).copy()
    df[TARGET] = (df["readmitted"] == "<30").astype(np.int8)

    flow = pd.DataFrame(steps, columns=["step", "encounters", "patients"])
    flow["readmitted_<30_rate"] = [
        (raw["readmitted"] == "<30").mean(),
        np.nan,
        df[TARGET].mean(),
    ]
    flow.loc[1, "readmitted_<30_rate"] = (
        raw.loc[~raw["discharge_disposition_id"].isin(EXPIRED_OR_HOSPICE_IDS), "readmitted"] == "<30"
    ).mean()
    return df, flow


def load_cohort(path: str | Path = DEFAULT_DATA_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    return build_cohort(load_raw(path))
