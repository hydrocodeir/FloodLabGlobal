"""Held-out inventory validation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .science import bootstrap_auc_ci

REQUIRED_COLUMNS = {"longitude", "latitude", "observed"}


def validate_inventory_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    clean = frame[list(REQUIRED_COLUMNS)].copy()
    for column in ("longitude", "latitude", "observed"):
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
    clean = clean.dropna()
    clean = clean[
        clean["longitude"].between(-180, 180)
        & clean["latitude"].between(-90, 90)
        & clean["observed"].isin([0, 1])
    ]
    clean["observed"] = clean["observed"].astype(int)
    if len(clean) < 20 or clean["observed"].nunique() != 2:
        raise ValueError("At least 20 valid points containing both classes 0 and 1 are required.")
    if len(clean) > 5_000:
        raise ValueError("A maximum of 5,000 validation points is accepted.")
    return clean.reset_index(drop=True)


def validation_metrics(sampled: pd.DataFrame, threshold: float = 3.4) -> dict[str, Any]:
    if not {"observed", "fsi"}.issubset(sampled.columns):
        raise ValueError("Validation samples must contain observed and fsi fields.")
    sampled = sampled.dropna(subset=["observed", "fsi"])
    y = sampled["observed"].astype(int).to_numpy()
    score = sampled["fsi"].astype(float).to_numpy()
    if len(y) < 10 or np.unique(y).size != 2:
        raise ValueError("Too few valid samples remain for validation.")
    prediction = (score >= threshold).astype(int)
    fpr, tpr, roc_thresholds = roc_curve(y, score)
    auc = float(roc_auc_score(y, score))
    ci_low, ci_high = bootstrap_auc_ci(y, score)
    return {
        "n": int(len(y)),
        "auc": auc,
        "auc_ci": (ci_low, ci_high),
        "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "confusion": confusion_matrix(y, prediction, labels=[0, 1]),
        "roc": pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": roc_thresholds}),
    }
