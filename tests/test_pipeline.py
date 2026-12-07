import numpy as np
import pandas as pd
import pytest

from readmission.data import EXPIRED_OR_HOSPICE_IDS, TARGET, build_cohort, load_cohort
from readmission.evaluation import choose_threshold, risk_tiers
from readmission.features import FEATURE_COLS, build_features, icd9_group
from readmission.modeling import split_data


def toy_raw():
    """Three patients: one with two encounters, one who died, one normal."""
    base = {"race": "Caucasian", "gender": "Female", "age": "[60-70)", "admission_type_id": 1,
            "admission_source_id": 7, "time_in_hospital": 3, "medical_specialty": np.nan,
            "num_lab_procedures": 40, "num_procedures": 1, "num_medications": 12,
            "number_outpatient": 0, "number_emergency": 0, "number_inpatient": 0,
            "diag_1": "428", "diag_2": "250.01", "diag_3": np.nan, "number_diagnoses": 7,
            "max_glu_serum": np.nan, "A1Cresult": ">8", "change": "Ch", "diabetesMed": "Yes"}
    from readmission.features import ALL_DRUGS
    base.update({d: "No" for d in ALL_DRUGS})
    rows = [
        {**base, "encounter_id": 20, "patient_nbr": 1, "discharge_disposition_id": 1, "readmitted": "NO"},
        {**base, "encounter_id": 10, "patient_nbr": 1, "discharge_disposition_id": 1, "readmitted": "<30"},
        {**base, "encounter_id": 30, "patient_nbr": 2, "discharge_disposition_id": 11, "readmitted": "NO"},
        {**base, "encounter_id": 40, "patient_nbr": 3, "discharge_disposition_id": 3, "readmitted": ">30"},
    ]
    return pd.DataFrame(rows)


def test_cohort_keeps_first_encounter_and_drops_deaths():
    cohort, flow = build_cohort(toy_raw())
    assert sorted(cohort["patient_nbr"]) == [1, 3]
    assert cohort.loc[cohort.patient_nbr == 1, "encounter_id"].item() == 10  # earliest encounter
    assert not cohort["discharge_disposition_id"].isin(EXPIRED_OR_HOSPICE_IDS).any()
    assert flow["encounters"].tolist() == [4, 3, 2]


def test_target_is_readmission_within_30_days_only():
    cohort, _ = build_cohort(toy_raw())
    by_patient = cohort.set_index("patient_nbr")[TARGET]
    assert by_patient[1] == 1 and by_patient[3] == 0  # ">30" is not a positive


@pytest.mark.parametrize("code,group", [
    ("250.83", "Diabetes"), ("428", "Circulatory"), ("786", "Respiratory"), ("V57", "Other"),
    ("E888", "Other"), (np.nan, "Missing"), ("996", "Injury"), ("153", "Neoplasms"),
])
def test_icd9_group(code, group):
    assert icd9_group(code) == group


def test_features_exclude_identifiers_target_and_protected_attributes():
    cohort, _ = build_cohort(toy_raw())
    X, y, audit = build_features(cohort)
    forbidden = {"encounter_id", "patient_nbr", "readmitted", TARGET, "race", "gender", "payer_code", "weight"}
    assert not forbidden & set(X.columns)
    assert list(X.columns) == FEATURE_COLS
    assert X.notna().all().all()
    assert X.loc[0, "a1c_tested"] == 1 and X.loc[0, "a1c_high"] == 1
    assert X.loc[0, "glucose_tested"] == 0
    assert set(audit.columns) == {"race", "gender", "age_band"}


def test_real_data_split_has_no_patient_overlap():
    cohort, _ = load_cohort()
    assert cohort["patient_nbr"].is_unique
    X, y, _ = build_features(cohort)
    s = split_data(X, y, cohort["patient_nbr"])
    assert len(s.X_train) + len(s.X_val) + len(s.X_test) == len(X)
    assert abs(s.y_test.mean() - y.mean()) < 0.005


def test_threshold_and_tiers():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=2000)
    y = (rng.uniform(size=2000) < p).astype(int)
    t = choose_threshold(y, p)
    assert 0 < t < 1
    tiers, (med, hi) = risk_tiers(p, p)
    assert med < hi
    assert abs((tiers == "High").mean() - 0.10) < 0.01
