"""Splitting, models and the clinical baseline.

Split: 60% train / 20% validation / 20% test, stratified on the label. The cohort has one
encounter per patient, so every patient is in exactly one split. The validation set is used
for early stopping, model selection and choosing the decision threshold; the test set is
used once, at the end.
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL_COLS, NUMERIC_COLS

SEED = 42


@dataclass
class Split:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def split_data(X: pd.DataFrame, y: pd.Series, patient_ids: pd.Series, seed: int = SEED) -> Split:
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)  # 0.25 * 0.8 = 0.2
    ids = [set(patient_ids.loc[part.index]) for part in (X_train, X_val, X_test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "patient appears in two splits"
    return Split(X_train, X_val, X_test, y_train, y_val, y_test)


# ---------------------------------------------------------------- clinical baseline

def lace_style_score(X: pd.DataFrame) -> pd.Series:
    """Approximation of the LACE readmission index (van Walraven et al., 2010).

    L = length of stay, A = acute (emergency) admission, C = comorbidity, E = ED visits in
    the past 6 months. The dataset has no Charlson index, so C uses the number of recorded
    diagnoses as a stand-in, and E uses prior-year emergency visits. Treat it as a simple
    rule-based reference point, not the validated LACE score.
    """
    los = X["time_in_hospital"]
    L = np.select([los < 1, los == 1, los == 2, los == 3, los <= 6, los <= 13], [0, 1, 2, 3, 4, 5], 7)
    A = np.where(X["admission_type"].astype(str).isin(["Emergency", "Urgent", "Trauma"]), 3, 0)
    C = np.clip(X["number_diagnoses"] - 4, 0, 5)
    E = np.clip(X["number_emergency"], 0, 4)
    return pd.Series(L + A + C + E, index=X.index, name="lace_style")


# ---------------------------------------------------------------- logistic regression

def make_logistic(C: float = 1.0) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30), CATEGORICAL_COLS),
    ])
    # class_weight="balanced" makes the rare class count as much as the common one during fitting
    return Pipeline([("pre", pre), ("clf", LogisticRegression(
        C=C, class_weight="balanced", max_iter=5000, random_state=SEED))])


def fit_logistic(split: Split, Cs=(0.01, 0.1, 1.0)) -> tuple[Pipeline, pd.DataFrame]:
    """Pick C by 5-fold CV PR-AUC on the training set, then refit on all of it."""
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for C in Cs:
        scores = cross_val_score(make_logistic(C), split.X_train, split.y_train,
                                 cv=cv, scoring="average_precision", n_jobs=-1)
        rows.append({"C": C, "cv_pr_auc": scores.mean(), "cv_pr_auc_sd": scores.std()})
    table = pd.DataFrame(rows)
    best_C = table.loc[table["cv_pr_auc"].idxmax(), "C"]
    model = make_logistic(best_C).fit(split.X_train, split.y_train)
    return model, table


# ---------------------------------------------------------------- LightGBM

LGBM_GRID = [
    {"num_leaves": 15, "min_child_samples": 100, "learning_rate": 0.03},
    {"num_leaves": 31, "min_child_samples": 50, "learning_rate": 0.03},
    {"num_leaves": 63, "min_child_samples": 50, "learning_rate": 0.03},
    {"num_leaves": 15, "min_child_samples": 200, "learning_rate": 0.01},
    {"num_leaves": 31, "min_child_samples": 200, "learning_rate": 0.01},
]


def fit_lightgbm(split: Split, grid=LGBM_GRID) -> tuple[lgb.LGBMClassifier, pd.DataFrame]:
    """Small grid search; each config early-stops on the validation set (never the test set).

    No class reweighting: the predicted probabilities stay calibrated, and the class imbalance
    is handled by choosing the decision threshold afterwards.
    """
    rows, best, best_score = [], None, -np.inf
    for params in grid:
        model = lgb.LGBMClassifier(
            n_estimators=3000, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=1.0, random_state=SEED, verbose=-1, **params)
        model.fit(split.X_train, split.y_train, eval_set=[(split.X_val, split.y_val)],
                  eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(200, first_metric_only=False, verbose=False)])
        p_val = model.predict_proba(split.X_val)[:, 1]
        score = average_precision_score(split.y_val, p_val)
        rows.append({**params, "best_iteration": model.best_iteration_, "val_pr_auc": score})
        if score > best_score:
            best, best_score = model, score
    return best, pd.DataFrame(rows)
