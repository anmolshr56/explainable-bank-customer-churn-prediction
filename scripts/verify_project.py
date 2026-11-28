"""Verify the inference app's model, threshold, and sample prediction."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "final_xgb_pipeline.joblib"
THRESHOLD = ROOT / "models" / "decision_threshold.json"

# A stable example profile matching the app's default input values.
SAMPLE_PROFILE = {
    "CreditScore": 650,
    "Geography": "France",
    "Gender": "Female",
    "Age": 40,
    "Tenure": 5,
    "Balance": 75000.0,
    "NumOfProducts": 1,
    "HasCrCard": 0,
    "IsActiveMember": 0,
    "EstimatedSalary": 100000.0,
}


def main() -> int:
    required_paths = (
        MODEL,
        THRESHOLD,
        ROOT / "app.py",
        ROOT / "recommendations.py",
    )
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Required project file missing: {path}")

    with THRESHOLD.open(encoding="utf-8") as handle:
        config = json.load(handle)
    threshold = float(config["threshold"])
    if not 0 < threshold < 1:
        raise ValueError(f"Invalid decision threshold: {threshold}")
    print(f"THRESHOLD: PASS ({threshold:.2f}; model={config.get('model')})")

    pipeline = joblib.load(MODEL)
    if not hasattr(pipeline, "predict_proba"):
        raise TypeError("Saved model does not provide predict_proba().")

    sample = pd.DataFrame([SAMPLE_PROFILE])
    probability = float(pipeline.predict_proba(sample)[0, 1])
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError(f"Invalid model score: {probability}")
    prediction = int(probability >= threshold)
    print(
        "MODEL LOAD/PREDICTION: PASS "
        f"(sample raw score={probability:.6f}; predicted_class={prediction})"
    )
    print("NOTE: this check uses the same version-compatible environment as the app.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"VERIFY FAILED: {exc}", file=sys.stderr)
        raise
