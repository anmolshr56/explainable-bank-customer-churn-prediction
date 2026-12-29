"""Recompute fold and threshold tables from stored row predictions.

Use --fresh to check the outputs of a new model and calibration run.
"""

import argparse

import numpy as np
import pandas as pd
from audit import source
from engine import ROOT, review
from scripts.validate_calibration import calculate_metrics
from scripts.validate_models_cv_export import evaluate_probabilities
from sklearn.model_selection import StratifiedKFold


def require(test, message):
    if not test:
        raise ValueError(message)


def compare(actual, expected, tol=2e-6, archived_isotonic=False):
    for name, value in actual.items():
        # The supplied 8-decimal export changes some ranking ties. Report the
        # difference openly and use the recomputed values in the paper.
        if archived_isotonic and name.removesuffix("_Mean") in ("ROC_AUC", "Average_Precision"):
            print(f"Isotonic {name}: original {expected[name]:.8f}, replay {value:.8f}")
            if abs(value - expected[name]) <= 0.0003:
                continue
        if not np.isclose(expected[name], value, rtol=0, atol=tol):
            raise ValueError(f"{name} expected {expected[name]}, obtained {value}")


def metrics(y, p, t):
    mask = p >= t
    tp = int(y[mask].sum())
    fp = int(mask.sum() - tp)
    fn = int(y.sum() - tp)
    return {
        "Threshold": t,
        "Precision": tp / (tp + fp),
        "Recall": tp / (tp + fn),
        "F1": 2 * tp / (2 * tp + fp + fn),
        "Flagged_Fraction": mask.mean(),
        "TP": tp,
        "FP": fp,
        "TN": len(y) - tp - fp - fn,
        "FN": fn,
    }


def grid(y, p):
    return [metrics(y, p, t / 100) for t in range(20, 71, 5)]


def capacity_analysis(data, out, prefix):
    frame = data.loc[data.Model == "XGBoost"]
    probabilities = frame.pivot(
        index="Source_Index", columns="Condition", values="Predicted_Probability"
    )
    y = frame[frame.Condition == "Weighted"].set_index("Source_Index").Actual_Exited
    records = []
    for size in [800, 1600]:
        queues = {}
        for condition in ("Weighted", "Unweighted"):
            ranked = probabilities[condition].nlargest(size + 1)
            require(ranked.iloc[-1] != ranked.iloc[-2], "A queue boundary needs a tie policy")
            queues[condition] = ranked.index[:size]
        a, b = queues["Unweighted"], queues["Weighted"]
        records.append(
            {
                "capacity": size,
                "both": len(a.intersection(b)),
                "unweighted_exits": int(y.loc[a].sum()),
                "weighted_exits": int(y.loc[b].sum()),
            }
        )
    pd.DataFrame(records).to_csv(out / f"{prefix}_capacity.csv", index=False)
    raw = frame.loc[frame.Condition == "Unweighted"]
    means = pd.DataFrame(
        [
            calculate_metrics(g.Actual_Exited, g.Predicted_Probability)
            for _, g in raw.groupby("Fold")
        ]
    ).mean()
    means.to_csv(out / f"{prefix}_unweighted_means.csv", header=["mean"])
    curve = grid(raw.Actual_Exited.to_numpy(), raw.Predicted_Probability.to_numpy())
    pd.DataFrame(curve).to_csv(out / f"{prefix}_unweighted_grid.csv", index=False)


def main(fresh):
    xt, xh, yt, yh = source()
    reference = ROOT / "reports/original"
    cv = ROOT / "results/validation_v2" if fresh else ROOT / "evidence"
    cal = ROOT / "results/calibration_validation_v3" if fresh else cv
    if not fresh and not cv.is_dir():
        raise FileNotFoundError(
            "Archived rows are local-only. Use python run_study.py to generate fresh scores."
        )
    data = pd.read_csv(cv / "cv_oof_predictions.csv")
    fold_table = pd.read_csv((cv if fresh else reference) / "cv_fold_results.csv")
    summary = pd.read_csv((cv if fresh else reference) / "cv_summary_results.csv")
    df = pd.read_csv(
        cal / "calibration_oof_probabilities.csv", index_col=0, float_precision="round_trip"
    )
    hold = pd.read_csv(
        cal / "calibration_holdout_probabilities.csv", index_col=0, float_precision="round_trip"
    )
    for table, labels in [(df, yt), (hold, yh)]:
        require(
            table.index.equals(labels.index) and np.array_equal(table.Actual_Exited, labels),
            "Row order or target mismatch",
        )
    require(len(data) == 64000 and len(fold_table) == 40, "Expected the complete eight settings")
    cal_table = pd.read_csv((cal if fresh else reference) / "calibration_outer_fold_results.csv")
    cal_summary = pd.read_csv((cal if fresh else reference) / "calibration_cv_summary.csv")
    scores, calibration = [], []
    for fold, (_, ix) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=42).split(xt, yt), 1
    ):
        target = yt.iloc[ix]
        part = data[data.Fold == fold]
        for (model, cond), sub in part.groupby(["Model", "Condition"]):
            require(
                np.array_equal(sub.Source_Index, target.index)
                and np.array_equal(sub.Actual_Exited, target),
                "CV row mismatch",
            )
            p = sub.Predicted_Probability.to_numpy()
            row = evaluate_probabilities(target, p)
            expected = fold_table.query("Fold==@fold and Condition==@cond and Model==@model").iloc[
                0
            ]
            compare(row, expected)
            scores.append(dict(Model=model, Condition=cond, **row))
            if model == "XGBoost" and cond == "Weighted":
                np.testing.assert_allclose(p, df.iloc[ix, 1], atol=6e-8, rtol=0)
        for name in df.columns[1:]:
            method = name.removeprefix("OOF_")
            result = calculate_metrics(target, df[name].iloc[ix])
            compare(
                result,
                cal_table.query("Fold==@fold and Method==@method").iloc[0],
                archived_isotonic=not fresh and method == "Isotonic_Calibrated",
            )
            calibration.append(dict(Method=method, **result))
    # Guard against accidental changes to the original rounded-score replay.
    if not fresh:
        iso = pd.DataFrame(calibration).groupby("Method").mean().loc["Isotonic_Calibrated"]
        compare({"ROC_AUC": 0.858546099, "Average_Precision": 0.677433636}, iso, tol=1e-7)
    for items, keys, expected in [
        (scores, ["Model", "Condition"], summary),
        (calibration, ["Method"], cal_summary),
    ]:
        for key, group in pd.DataFrame(items).groupby(keys):
            row = expected.set_index(keys).loc[key if len(key) > 1 else key[0]]
            compare(
                {name + "_Mean": val for name, val in group.mean(numeric_only=True).items()},
                row,
                archived_isotonic=not fresh and key[0] == "Isotonic_Calibrated",
            )
    if not fresh:
        np.testing.assert_allclose(
            [r.score for r in review(xh)], hold.iloc[:, 1], atol=6e-8, rtol=0
        )
    lines = []
    for i, col in enumerate(df.columns[1:], 1):
        method = col.removeprefix("OOF_")
        curve = grid(yt.to_numpy(), df[col].to_numpy())
        chosen = max(curve, key=lambda d: (d["F1"], d["Precision"], -abs(d["Threshold"] - 0.5)))
        lines.extend(dict(Method=method, **row) for row in curve)
        print(method, chosen["Threshold"], round(chosen["F1"], 6))
        if not fresh:
            if i == 1:
                for row, ref in zip(
                    curve,
                    pd.read_csv(reference / "oof_threshold_curve.csv").to_dict("records"),
                    strict=True,
                ):
                    compare(row, ref)
            ref = pd.read_csv(reference / "calibrated_oof_threshold_summary.csv").iloc[i - 1]
            compare(
                {
                    "OOF_Selected_Threshold": chosen["Threshold"],
                    "OOF_F1_at_Selected_Threshold": chosen["F1"],
                },
                ref,
            )
            refs = pd.read_csv(reference / "calibrated_holdout_threshold_comparison.csv")
            for j, t in enumerate([0.50, chosen["Threshold"]]):
                compare(
                    metrics(yh.to_numpy(), hold.iloc[:, i].to_numpy(), t), refs.iloc[2 * i - 2 + j]
                )
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    capacity_analysis(data, out, "fresh" if fresh else "original")
    curve_rows = []
    for name, column in zip(["Raw", "Sigmoid", "Isotonic"], df.columns[1:], strict=True):
        for b, group in df.groupby(np.minimum((df[column] * 10).astype(int), 9)):
            curve_rows.append(
                {
                    "method": name,
                    "bin": b,
                    "mean_score": group[column].mean(),
                    "exit_rate": group.Actual_Exited.mean(),
                }
            )
    pd.DataFrame(curve_rows).to_csv(
        out / ("fresh_reliability.csv" if fresh else "reliability.csv"), index=False
    )
    pd.DataFrame(calibration).groupby("Method").mean().to_csv(
        out / ("fresh_calibration.csv" if fresh else "original_calibration.csv")
    )
    pd.DataFrame(lines).to_csv(
        out / ("fresh_grid.csv" if fresh else "original_grid.csv"), index=False
    )
    print("Recomputed 40 model folds and 15 calibration folds. See the ranking comparisons above.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fresh", action="store_true")
    main(cli.parse_args().fresh)
