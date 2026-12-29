import unittest

from recommendations import generate_recommendations, risk_band


def recommendation_ids(candidates):
    return [item["Recommendation_ID"] for item in candidates]


class RecommendationTests(unittest.TestCase):
    def test_zero_balance_does_not_trigger_balance_action(self):
        profile = {"IsActiveMember": 1, "NumOfProducts": 1, "Balance": 0, "Tenure": 5}
        shap = {"Balance": 0.6, "Age": 0.8, "Number of Products": 0.4}
        candidates, _ = generate_recommendations(profile, shap, 1, 0.65, 0.55)
        self.assertNotIn("Relationship-focused service", recommendation_ids(candidates))

    def test_tiny_tenure_contribution_does_not_trigger_action(self):
        profile = {"IsActiveMember": 1, "NumOfProducts": 1, "Balance": 1000, "Tenure": 1}
        shap = {"Age": 0.8, "Number of Products": 0.6, "Balance": 0.4, "Tenure": 0.01}
        candidates, _ = generate_recommendations(profile, shap, 1, 0.65, 0.55)
        self.assertNotIn("Early relationship support", recommendation_ids(candidates))

    def test_recommendations_sort_by_shap_contribution(self):
        profile = {"IsActiveMember": 0, "NumOfProducts": 3, "Balance": 80000, "Tenure": 1}
        shap = {"Is Active Member": 0.25, "Number of Products": 0.75, "Balance": 0.6, "Tenure": 0.4}
        candidates, _ = generate_recommendations(profile, shap, 1, 0.80, 0.55)
        self.assertEqual(candidates[0]["Recommendation_ID"], "Product portfolio review")
        values = [item["SHAP_Value_Raw_Margin"] for item in candidates]
        self.assertEqual(values, sorted(values, reverse=True))

    def test_below_threshold_label_is_not_low_risk_claim(self):
        profile = {"IsActiveMember": 0, "NumOfProducts": 3, "Balance": 80000, "Tenure": 1}
        candidates, band = generate_recommendations(
            profile, {"Is Active Member": 2.0}, 0, 0.42, 0.55
        )
        self.assertEqual(band, "Below threshold")
        self.assertEqual(recommendation_ids(candidates), ["Routine engagement monitoring"])

    def test_risk_band_boundaries(self):
        self.assertEqual(risk_band(0.5499, 0.55, 0.75), "Below threshold")
        self.assertEqual(risk_band(0.55, 0.55, 0.75), "Medium")
        self.assertEqual(risk_band(0.75, 0.55, 0.75), "High")


if __name__ == "__main__":
    unittest.main()
