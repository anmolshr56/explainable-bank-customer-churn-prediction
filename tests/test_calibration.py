"""Check the shipped calibration maps independently of the private development files."""

import json
import unittest

import numpy as np
import pandas as pd
from calibration import CalibrationCurve, load_curve
from engine import MODELS, ROOT, example, review


class CalibrationTests(unittest.TestCase):
    def test_examples(self):
        cases = pd.DataFrame([example(case) for case in ("Case A", "Case B", "Case C")])
        for key, rates in {
            "original": [61 / 374, 65 / 205, 118 / 125],
            "fresh": [31 / 183, 46 / 151, 69 / 79],
        }.items():
            results = review(cases, key)
            for result, expected in zip(results, rates, strict=True):
                self.assertAlmostEqual(result.estimate.probability, expected)
                self.assertAlmostEqual(
                    result.estimate.exits / result.estimate.observations, expected
                )
                self.assertEqual(result.flagged, result.score >= result.model.cutoff)
            self.assertEqual(results[1].flagged, key == "original")
            self.assertLess(results[1].estimate.probability, results[1].model.cutoff)

    def test_monotone_and_bounded(self):
        for spec in MODELS.values():
            curve = load_curve(ROOT / "models" / spec.filename)
            rates = curve.predict(np.linspace(0, 1, 10001))
            self.assertTrue(np.all((0 <= rates) & (rates <= 1)))
            self.assertTrue(np.all(np.diff(rates) >= 0))
            self.assertTrue(curve.estimate(0).clipped)
            self.assertTrue(curve.estimate(1).clipped)
            self.assertIsNone(curve.estimate(0).observations)
            self.assertEqual(sum(n for n, _ in curve.counts.values()), 8000)
            self.assertEqual(sum(e for _, e in curve.counts.values()), 1630)

    def test_interpolation_has_no_group_count(self):
        for spec in MODELS.values():
            curve = load_curve(ROOT / "models" / spec.filename)
            i = int(np.where(np.diff(curve.y) > 0)[0][0])
            point = curve.estimate((curve.x[i] + curve.x[i + 1]) / 2)
            self.assertAlmostEqual(point.probability, (curve.y[i] + curve.y[i + 1]) / 2)
            self.assertFalse(point.clipped)
            self.assertIsNone(point.observations)

    def test_wrong_booster_rejected(self):
        root = ROOT / "models"
        data = json.loads((root / "churn.isotonic.json").read_text())
        with self.assertRaises(ValueError):
            CalibrationCurve(data, root / "fresh.ubj")

    def test_invalid_scores(self):
        curve = load_curve(ROOT / "models" / "fresh.ubj")
        for value in [float("nan"), float("inf"), -0.01, 1.1]:
            with self.assertRaises(ValueError):
                curve.estimate(value)
