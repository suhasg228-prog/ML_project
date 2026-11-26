#!/usr/bin/env python3
"""Train and export a small Pima Indians Diabetes logistic-regression demo model."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "pima-indians-diabetes.csv"
MODEL_PATH = ROOT / "public" / "model.json"

FEATURES = [
    "pregnancies",
    "glucose",
    "diastolic_bp",
    "skin_thickness",
    "insulin",
    "bmi",
    "diabetes_pedigree",
    "age",
]
ZERO_AS_MISSING = ["glucose", "diastolic_bp", "skin_thickness", "insulin", "bmi"]
UNITS = {
    "pregnancies": "count",
    "glucose": "mg/dL",
    "diastolic_bp": "mmHg",
    "skin_thickness": "mm",
    "insulin": "μU/mL",
    "bmi": "kg/m²",
    "diabetes_pedigree": "score",
    "age": "years",
}


def load_data() -> tuple[np.ndarray, np.ndarray]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    with DATA_PATH.open(newline="", encoding="utf-8") as csv_file:
        records = np.asarray([[float(value) for value in row] for row in csv.reader(csv_file)])

    if records.shape[1] != len(FEATURES) + 1:
        raise ValueError(f"Expected 9 CSV columns, found {records.shape[1]}")

    inputs = records[:, :-1].copy()
    target = records[:, -1].astype(int)
    for feature in ZERO_AS_MISSING:
        feature_index = FEATURES.index(feature)
        inputs[inputs[:, feature_index] == 0, feature_index] = np.nan
    return inputs, target


def main() -> None:
    inputs, target = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        inputs,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    )
    pipeline.fit(x_train, y_train)

    classifier = pipeline.named_steps["classifier"]
    scaler = pipeline.named_steps["scaler"]
    imputer = pipeline.named_steps["imputer"]
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    records = np.genfromtxt(DATA_PATH, delimiter=",")
    positives = int(np.sum(target == 1))
    negatives = int(np.sum(target == 0))
    model = {
        "model_name": "Logistic regression",
        "dataset_name": "Pima Indians Diabetes Database",
        "features": FEATURES,
        "units": UNITS,
        "zero_as_missing": ZERO_AS_MISSING,
        "medians": [float(value) for value in imputer.statistics_],
        "means": [float(value) for value in scaler.mean_],
        "scales": [float(value) for value in scaler.scale_],
        "coefficients": [float(value) for value in classifier.coef_[0]],
        "intercept": float(classifier.intercept_[0]),
        "threshold": 0.5,
        "dataset": {
            "rows": int(len(target)),
            "predictors": len(FEATURES),
            "positive": positives,
            "negative": negatives,
            "positive_percent": round(100 * positives / len(target), 1),
            "zero_placeholders": {
                name: int(np.sum(records[:, FEATURES.index(name)] == 0))
                for name in ZERO_AS_MISSING
            },
        },
        "evaluation": {
            "method": "stratified 80/20 holdout; random_state=42",
            "train_rows": int(len(y_train)),
            "test_rows": int(len(y_test)),
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        },
        "caveat": "Educational demonstration only; not clinically validated or suitable for diagnosis.",
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.write_text(json.dumps(model, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(MODEL_PATH), "dataset": model["dataset"], "evaluation": model["evaluation"]}, indent=2))


if __name__ == "__main__":
    main()
