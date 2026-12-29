"""Rebuild the full-development-set booster without changing the two released models."""

import numpy as np
import pandas as pd
from audit import source
from engine import ROOT, encode
from scripts.validate_calibration import make_base_pipeline


def main():
    train, test, labels, actual = source()
    model = make_base_pipeline(42).fit(train, labels)
    for frame in (train, test):
        transformed = model.named_steps["preprocessor"].transform(frame)
        np.testing.assert_array_equal(transformed.astype("float32"), encode(frame))
    scores = model.predict_proba(test)[:, 1]
    path = ROOT / "evidence/fresh_holdout.csv"
    if path.exists():
        saved = pd.read_csv(path, index_col=0, float_precision="round_trip")
        np.testing.assert_array_equal(saved.index, test.index)
        np.testing.assert_array_equal(saved.Actual_Exited, actual)
        np.testing.assert_array_equal(saved.Holdout_Raw_Weighted_XGBoost, scores)
        print("Matched all 2,000 saved fresh scores exactly.")
    output = ROOT / "results/fresh.ubj"
    output.parent.mkdir(parents=True, exist_ok=True)
    model.named_steps["classifier"].model_.get_booster().save_model(output)
    print("Saved", output)


if __name__ == "__main__":
    main()
