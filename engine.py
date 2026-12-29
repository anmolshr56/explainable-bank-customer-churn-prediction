"""Run either fitted churn model and explain its raw margin."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from calibration import Estimate, load_curve
from recommendations import generate_recommendations

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT / "models/transform.json").read_text(encoding="utf-8"))
CUT = SPEC["threshold"]
HIGH = SPEC["high"]
NAMES = [
    "Credit score",
    "Age",
    "Tenure",
    "Balance",
    "Number of Products",
    "Has credit card",
    "Is Active Member",
    "Estimated salary",
]
NAMES += [f"{name} = {level}" for name, levels in SPEC["categorical"].items() for level in levels]
EXAMPLES = {
    "Case A": [700, "France", "Female", 35, 5, 0.0, 1, 1, 1, 60000.0],
    "Case B": [610, "Germany", "Male", 45, 2, 120000.0, 2, 1, 0, 80000.0],
    "Case C": [590, "Germany", "Male", 48, 1, 0.0, 3, 1, 0, 80000.0],
}


def example(label):
    return dict(zip(SPEC["columns"], EXAMPLES[label], strict=True))


@dataclass(frozen=True)
class ModelSpec:
    label: str
    filename: str
    cutoff: float
    report_prefix: str


MODELS = {
    "original": ModelSpec("Original", "churn.ubj", CUT, "audit/original"),
    "fresh": ModelSpec("Fresh", "fresh.ubj", 0.65, "rerun/fresh"),
}


@lru_cache(maxsize=len(MODELS))
def booster(model_key="original"):
    model = xgb.Booster()
    model.load_model(ROOT / "models" / MODELS[model_key].filename)
    model.set_param({"nthread": 2})
    if model.num_features() != len(NAMES) or model.num_boosted_rounds() != 300:
        raise ValueError("Unexpected model dimensions. Restore the original model files.")
    return model


def encode(frame):
    """Use the training means, scales and category order. Reject unsupported inputs."""
    if frame.empty or not frame.columns.is_unique or set(frame.columns) != set(SPEC["columns"]):
        raise ValueError("Supply exactly the ten supported profile fields.")
    numeric = frame[SPEC["numeric"]].astype("float64").to_numpy()
    for i, name in enumerate(SPEC["numeric"]):
        low, high = SPEC["bounds"][name]
        col = numeric[:, i]
        if not np.all(np.isfinite(col) & (col >= low) & (col <= high)):
            raise ValueError(f"{name} must lie between {low:g} and {high:g}.")
        if name not in ("Balance", "EstimatedSalary") and np.any(col != np.floor(col)):
            raise ValueError(f"{name} must be a whole number.")
    values = [(numeric - SPEC["mean"]) / SPEC["scale"]]
    for name, levels in SPEC["categorical"].items():
        if not frame[name].isin(levels).all():
            raise ValueError(f"Unsupported {name} category.")
        values.append(frame[name].to_numpy()[:, None] == np.array(levels))
    return np.column_stack(values).astype("float32")


@dataclass(frozen=True)
class Review:
    score: float
    band: str
    baseline: float
    margin: float
    contributions: dict
    suggestions: list
    model: ModelSpec = MODELS["original"]

    @property
    def estimate(self) -> Estimate:
        return load_curve(ROOT / "models" / self.model.filename).estimate(self.score)

    @property
    def flagged(self):
        return self.score >= self.model.cutoff


def review(frame, model_key="original"):
    spec = MODELS[model_key]
    matrix = xgb.DMatrix(encode(frame), nthread=2)
    model = booster(model_key)
    scores = model.predict(matrix)
    margins = model.predict(matrix, output_margin=True)
    # Exact tree contributions include the baseline in the last column.
    parts = model.predict(matrix, pred_contribs=True, approx_contribs=False)
    if not np.allclose(parts.sum(axis=1), margins, atol=2e-5, rtol=1e-5):
        raise RuntimeError("Tree contributions do not reconstruct the model margin.")
    profiles = frame.to_dict("records")
    result = []
    for row, p, margin, terms in zip(profiles, scores, margins, parts, strict=True):
        contributions = dict(zip(NAMES, map(float, terms[:-1]), strict=True))
        actions, band = generate_recommendations(
            row, contributions, int(float(p) >= spec.cutoff), float(p), spec.cutoff, HIGH
        )
        result.append(
            Review(float(p), band, float(terms[-1]), float(margin), contributions, actions, spec)
        )
    return result


def explanation(profile, result):
    """Show original inputs next to contributions for each encoded model feature."""
    values = [profile[name] for name in SPEC["numeric"]]
    values += [
        int(profile[k] == level) for k, levels in SPEC["categorical"].items() for level in levels
    ]
    table = pd.DataFrame(
        {
            "Model input": NAMES,
            "Value": values,
            "SHAP (margin)": list(result.contributions.values()),
        }
    )
    return table.sort_values("SHAP (margin)", key=abs, ascending=False, ignore_index=True)
