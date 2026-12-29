import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def test_switch_profiles(self):
        root = Path(__file__).resolve().parents[1]
        app = AppTest.from_file(str(root / "app.py"), default_timeout=45).run()
        self.assertFalse(app.exception)
        for i, score in enumerate(["0.3877", "0.6038", "0.9762"]):
            app.button[i].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any(score in part.value for part in app.markdown))

    def test_switch_fit_and_keep_inputs(self):
        root = Path(__file__).resolve().parents[1]
        app = AppTest.from_file(str(root / "app.py"), default_timeout=45).run()
        for key, score, pct, threshold, action in [
            ("original", "0.6038", "60.38%", 0.55, "Relationship-focused service"),
            ("fresh", "0.5940", "59.40%", 0.65, "Routine engagement monitoring"),
            ("original", "0.6038", "60.38%", 0.55, "Relationship-focused service"),
        ]:
            app.radio[0].set_value(key).run()
            self.assertFalse(app.exception)
            text = " ".join(x.value for x in app.markdown)
            for term in (
                score,
                pct,
                action,
                "31.71%",
                "30.46%",
                "65 exits in 205 records",
                "46 exits in 151 records",
                f"Review cutoff {threshold:.2f}",
            ):
                self.assertIn(term, text)
            self.assertEqual(app.select_slider[0].value, threshold)
        app.number_input(key="Balance").set_value(32345.67).run()
        app.radio[0].set_value("fresh").run()
        self.assertEqual(app.number_input(key="Balance").value, 32345.67)
        self.assertFalse(app.exception)
