"""Read a model-specific isotonic curve. No training libraries are needed in the app."""

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Estimate:
    probability: float
    observations: int | None = None
    exits: int | None = None
    clipped: bool = False


class CalibrationCurve:
    def __init__(self, data, model_path):
        if data["model_sha256"] != hashlib.sha256(model_path.read_bytes()).hexdigest():
            raise ValueError("The calibration curve belongs to another model.")
        groups = data["groups"]
        x, y = [], []
        self.counts = {}
        for group in groups:
            left, right = group["min_score"], group["max_score"]
            n, exits = group["records"], group["exits"]
            if not (0 <= left <= right <= 1 and n > 0 and 0 <= exits <= n):
                raise ValueError("Invalid calibration group.")
            rate = exits / n
            if x and (left <= x[-1] or rate <= y[-1]):
                raise ValueError("Calibration groups must be ordered and disjoint.")
            x.append(left)
            y.append(rate)
            if left < right:
                x.append(right)
                y.append(rate)
            self.counts[rate] = (n, exits)
        if not x or sum(n for n, _ in self.counts.values()) != data["development_rows"]:
            raise ValueError("Incomplete calibration curve.")
        self.x = np.asarray(x)
        self.y = np.asarray(y)

    def predict(self, scores):
        values = np.asarray(scores, dtype=float)
        if not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
            raise ValueError("Expected raw scores between zero and one.")
        # Linear interpolation between fitted blocks and clipping at both endpoints.
        return np.interp(values, self.x, self.y)

    def estimate(self, score):
        probability = float(self.predict(score))
        if score < self.x[0] or score > self.x[-1]:
            return Estimate(probability, clipped=True)
        n, exits = self.counts.get(probability, (None, None))
        return Estimate(probability, n, exits)


@lru_cache(maxsize=2)
def load_curve(model_path: Path):
    path = model_path.with_suffix(".isotonic.json")
    return CalibrationCurve(json.loads(path.read_text(encoding="utf-8")), model_path)
