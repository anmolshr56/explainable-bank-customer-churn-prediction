"""Rebuild the two app curves from development predictions and evaluate the frozen fits."""

import hashlib
import json

import numpy as np
import pandas as pd
from audit import source
from calibration import CalibrationCurve
from engine import EXAMPLES, MODELS, ROOT, example, review
from scripts.validate_calibration import expected_calibration_error
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss


def fit_curve(key, training_labels, model_path):
    # Never use full-training fitted scores, calibrated columns or holdout rows for fitting.
    filename = {"original": "calibration_oof_probabilities.csv", "fresh": "fresh_oof.csv"}[key]
    scores = pd.read_csv(
        ROOT / "evidence" / filename,
        index_col=0,
        float_precision="round_trip",
        usecols=["Original_Row_Index", "Actual_Exited", "OOF_Raw_Weighted_XGBoost"],
    )
    np.testing.assert_array_equal(scores.index, training_labels.index)
    np.testing.assert_array_equal(scores.Actual_Exited, training_labels)
    x = scores.OOF_Raw_Weighted_XGBoost.to_numpy()
    y = training_labels.to_numpy()
    reference = IsotonicRegression(out_of_bounds="clip").fit(x, y)
    fitted = reference.predict(x)
    groups = []
    for level in np.unique(fitted):
        mask = fitted == level
        groups.append(
            {
                "min_score": float(x[mask].min()),
                "max_score": float(x[mask].max()),
                "records": int(mask.sum()),
                "exits": int(y[mask].sum()),
            }
        )
    data = {
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "development_rows": len(x),
        "groups": groups,
    }
    curve = CalibrationCurve(data, model_path)
    test = np.concatenate([x, np.linspace(0, 1, 10001)])
    np.testing.assert_allclose(curve.predict(test), reference.predict(test), rtol=0, atol=1e-12)
    return data, reference


def main():
    train, test, labels, actual = source()
    if not train.index.intersection(test.index).empty:
        raise ValueError("The development and holdout partitions overlap.")
    output = ROOT / "results" / "display_calibration"
    output.mkdir(exist_ok=True, parents=True)
    metrics, examples = [], []
    for key, model in MODELS.items():
        path = ROOT / "models" / model.filename
        release = path.with_suffix(".isotonic.json")
        reference = None
        if (ROOT / "evidence").is_dir():
            data, reference = fit_curve(key, labels, path)
            (output / release.name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            if release.exists() and data != json.loads(release.read_text(encoding="utf-8")):
                raise ValueError(f"Rebuilt curve differs from {release.name}")
            print(f"{model.label} curve rebuilt using {len(train)} development records.")
        else:
            print("No private exports. Checking the packaged curve on the holdout only.")
        if not release.exists():
            print("New candidate curve written under results. Install it before evaluating.")
            continue
        rows = review(test, key)
        raw = np.array([r.score for r in rows])
        calibrated = np.array([r.estimate.probability for r in rows])
        if reference is not None:
            np.testing.assert_allclose(calibrated, reference.predict(raw), rtol=0, atol=1e-12)
        np.testing.assert_array_equal([r.flagged for r in rows], raw >= model.cutoff)
        for label, values in [("Raw", raw), ("Isotonic", calibrated)]:
            metrics.append(
                {
                    "model": model.label,
                    "scale": label,
                    "rows": len(rows),
                    "brier": brier_score_loss(actual, values),
                    "ece": expected_calibration_error(actual.to_numpy(), values),
                }
            )
        for case in EXAMPLES:
            r = review(pd.DataFrame([example(case)]), key)[0]
            examples.append(
                {
                    "model": model.label,
                    "case": case,
                    "raw_score": r.score,
                    "calibrated_probability": r.estimate.probability,
                    "cutoff": model.cutoff,
                    "flagged": r.flagged,
                }
            )
    if len(metrics) != 2 * len(MODELS):
        return
    for name, records in [("probability_audit", metrics), ("probability_examples", examples)]:
        frame = pd.DataFrame(records)
        filename = name + ".csv"
        frame.to_csv(output / filename, index=False)
        released = ROOT / "reports" / "audit" / filename
        if released.exists():
            pd.testing.assert_frame_equal(frame, pd.read_csv(released), rtol=0, atol=1e-12)
        print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
