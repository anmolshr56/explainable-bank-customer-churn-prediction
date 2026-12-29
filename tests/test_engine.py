import unittest
from math import exp

import pandas as pd
from engine import example, explanation, review
from recommendations import generate_recommendations
from visuals import pdf_report


class EngineTests(unittest.TestCase):
    def test_paper_cases(self):
        expected = [
            ("Case A", 0.38771680, "Below threshold", "Routine engagement monitoring"),
            ("Case B", 0.60376090, "Medium", "Relationship-focused service"),
            ("Case C", 0.97624296, "High", "Product portfolio review"),
        ]
        rows = [example(k[0]) for k in expected]
        for r, (_, p, band, title), row in zip(review(pd.DataFrame(rows)), expected, rows):
            with self.subTest(score=p):
                self.assertAlmostEqual(r.score, p, places=6)
                self.assertEqual(r.band, band)
                self.assertEqual(r.suggestions[0]["Recommendation_ID"], title)
                self.assertAlmostEqual(
                    r.baseline + sum(r.contributions.values()), r.margin, places=4
                )
                self.assertAlmostEqual(1 / (1 + exp(-r.margin)), p, places=6)
                self.assertEqual(len(explanation(row, r)), 13)
                self.assertTrue(pdf_report(row, r).startswith(b"%PDF"))

    def test_input_order_irrelevant(self):
        row = pd.DataFrame([example("Case C")])
        self.assertEqual(review(row), review(row[row.columns[::-1]]))

    def test_invalid_values(self):
        for key, bad in [
            ("Age", 17),
            ("Balance", float("inf")),
            ("Gender", "unknown"),
            ("Tenure", float("nan")),
            ("NumOfProducts", 2.5),
            ("IsActiveMember", 2),
        ]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                review(pd.DataFrame([{**example("Case A"), key: bad}]))

    def test_identifiers_rejected(self):
        with self.assertRaises(ValueError):
            review(pd.DataFrame([{**example("Case A"), "CustomerId": 12}]))

    def test_other_inputs_count_towards_rank(self):
        parts = {"Age": 4, "Geography = Spain": 3, "Credit score": 2, "Balance": 1.5}
        choices, _ = generate_recommendations(example("Case B"), parts, 1, 0.63)
        self.assertEqual(choices[0]["Recommendation_ID"], "Targeted retention review")

    def test_minimum_share_is_inclusive(self):
        choices, _ = generate_recommendations(example("Case B"), {"Age": 9, "Balance": 1}, 1, 0.55)
        self.assertEqual(choices[0]["Positive_Share"], 0.1)

    def test_conflicting_decision_rejected(self):
        with self.assertRaises(ValueError):
            generate_recommendations(example("Case A"), {}, 1, 0.1)

    def test_fresh_examples_and_model_identity(self):
        from engine import booster

        self.assertIsNot(booster("original"), booster("fresh"))
        frame = pd.DataFrame([example(name) for name in ("Case A", "Case B", "Case C")])
        expected = [
            (0.354204804, False, "Routine engagement monitoring"),
            (0.593997955, False, "Routine engagement monitoring"),
            (0.960949123, True, "Product portfolio review"),
        ]
        for r, (score, flagged, primary) in zip(review(frame, "fresh"), expected, strict=True):
            self.assertAlmostEqual(r.score, score, places=6)
            self.assertEqual(r.model.cutoff, 0.65)
            self.assertEqual(r.flagged, flagged)
            self.assertEqual(r.suggestions[0]["Recommendation_ID"], primary)
            self.assertAlmostEqual(r.baseline + sum(r.contributions.values()), r.margin, places=4)
        with self.assertRaises(KeyError):
            review(frame, "unknown")
