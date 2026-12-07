"""Metrics suited to a rare outcome (about 9% readmitted within 30 days).

Accuracy is not reported as a headline number: predicting "nobody is readmitted" already
scores about 91%. The metrics that matter here are ranking quality (ROC-AUC, PR-AUC),
probability quality (Brier score, calibration) and, at a chosen threshold, how many of the
readmitted patients are caught (recall) and how many flags are correct (precision).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, fbeta_score,
    precision_score, recall_score, roc_auc_score,
)


def ranking_metrics(y, score) -> dict:
    return {"roc_auc": roc_auc_score(y, score), "pr_auc": average_precision_score(y, score)}


def threshold_metrics(y, p, threshold: float) -> dict:
    pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "flagged_share": pred.mean(),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "f2": fbeta_score(y, pred, beta=2, zero_division=0),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def full_report(y, p, threshold: float) -> dict:
    return {**ranking_metrics(y, p), "brier": brier_score_loss(y, p), **threshold_metrics(y, p, threshold)}


def choose_threshold(y_val, p_val, beta: float = 2.0) -> float:
    """Threshold that maximizes F-beta on the validation set.

    beta=2 counts recall twice as much as precision: missing a patient who will be readmitted
    is assumed to cost more than an unnecessary follow-up call.
    """
    grid = np.unique(np.quantile(p_val, np.linspace(0.01, 0.99, 197)))
    scores = [fbeta_score(y_val, (p_val >= t).astype(int), beta=beta, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def risk_tiers(p_val, p_test, high_share: float = 0.10, medium_share: float = 0.20):
    """Capacity-based tiers: the top 10% of risk is High, the next 20% Medium, the rest Low.

    Cut-offs come from the validation set and are then applied to the test set.
    """
    hi = np.quantile(p_val, 1 - high_share)
    med = np.quantile(p_val, 1 - high_share - medium_share)
    tiers = np.where(p_test >= hi, "High", np.where(p_test >= med, "Medium", "Low"))
    return pd.Categorical(tiers, categories=["Low", "Medium", "High"], ordered=True), (med, hi)


def subgroup_report(y, p, groups: pd.DataFrame, threshold: float, min_n: int = 200) -> pd.DataFrame:
    """Performance per demographic group. Groups smaller than min_n are left out (too noisy)."""
    rows = []
    y, p = np.asarray(y), np.asarray(p)
    for col in groups.columns:
        for level, idx in groups.groupby(col, observed=True).indices.items():
            if len(idx) < min_n or y[idx].min() == y[idx].max():
                continue
            pred = p[idx] >= threshold
            rows.append({
                "attribute": col, "group": level, "n": len(idx),
                "readmit_rate": y[idx].mean(), "mean_predicted": p[idx].mean(),
                "roc_auc": roc_auc_score(y[idx], p[idx]),
                "recall": pred[y[idx] == 1].mean(), "flagged_share": pred.mean(),
            })
    return pd.DataFrame(rows)
