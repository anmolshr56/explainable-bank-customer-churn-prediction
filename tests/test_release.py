"""Check the paper's reported decisions and the downloadable profile reviews."""

import unittest

import pandas as pd

from engine import EXAMPLES, MODELS, ROOT, example, review
from visuals import pdf_report


class ReleaseTests(unittest.TestCase):
    def test_holdout_counts_and_selected_cutoffs(self):
        table = pd.read_csv(ROOT / "reports/audit/model_comparison.csv")
        self.assertEqual(len(table), 6)
        for name, model in MODELS.items():
            rows = table[table.model == name]
            self.assertEqual(set(rows.cutoff), {0.50, 0.55, 0.65})
            self.assertEqual(rows.loc[rows.default, "cutoff"].tolist(), [model.cutoff])
            grid = pd.read_csv(ROOT / f"reports/{model.report_prefix}_grid.csv")
            raw = grid[grid.Method == "Raw_Weighted_XGBoost"]
            self.assertEqual(len(raw), 11)
            self.assertEqual(raw.loc[raw.F1.idxmax(), "Threshold"], model.cutoff)
            for row in rows.itertuples():
                with self.subTest(model=name, cutoff=row.cutoff):
                    self.assertEqual(row.tp + row.fn, 407)
                    self.assertEqual(row.tn + row.fp, 1593)
                    self.assertEqual(row.tp + row.fp, row.reviews)
                    self.assertAlmostEqual(row.f1, 2 * row.tp / (2 * row.tp + row.fp + row.fn))
                    expected = raw.loc[raw.Threshold == row.cutoff, "F1"].item()
                    self.assertAlmostEqual(row.oof_f1, expected)

    def test_example_values_match_published_tables(self):
        rows = pd.read_csv(ROOT / "reports/audit/probability_examples.csv")
        self.assertEqual(len(rows), len(EXAMPLES) * len(MODELS))
        for name, model in MODELS.items():
            group = rows[rows.model == model.label].set_index("case")
            for case in EXAMPLES:
                with self.subTest(model=name, case=case):
                    result = review(pd.DataFrame([example(case)]), name)[0]
                    row = group.loc[case]
                    self.assertAlmostEqual(result.score, row.raw_score, places=6)
                    self.assertAlmostEqual(result.estimate.probability, row.calibrated_probability)
                    self.assertEqual(result.flagged, row.flagged)
                    self.assertEqual(result.model.cutoff, row.cutoff)

    def test_both_profile_pdf_downloads(self):
        profile = example("Case B")
        frame = pd.DataFrame([profile])
        reviews = {key: review(frame, key)[0] for key in MODELS}
        for key, result in reviews.items():
            with self.subTest(model=key):
                content = pdf_report(profile, result, reviews)
                self.assertTrue(content.startswith(b"%PDF-"))
                self.assertTrue(content.rstrip().endswith(b"%%EOF"))
