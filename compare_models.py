"""Reproduce both operating points and compare decisions on the same customers."""

import json
from collections import Counter

import numpy as np
import pandas as pd

from audit import counts, groups, source
from engine import EXAMPLES, MODELS, ROOT, example, review


def check_exports(key, train, labels, test, actual, scores, grid):
    """The local edition can also check scores against independent saved exports."""
    prefix = "calibration" if key == "original" else "fresh"
    for split, frame, target in [("holdout", test, actual), ("oof", train, labels)]:
        suffix = "_probabilities" if key == "original" else ""
        path = ROOT / "evidence" / f"{prefix}_{split}{suffix}.csv"
        raw = pd.read_csv(path, index_col=0, float_precision="round_trip")
        np.testing.assert_array_equal(raw.index, frame.index)
        np.testing.assert_array_equal(raw.Actual_Exited, target)
        if split == "holdout":
            exported = raw.Holdout_Raw_Weighted_XGBoost.to_numpy()
            error = np.max(np.abs(exported - scores))
            np.testing.assert_allclose(
                exported, scores, atol=5.01e-9 if key == "original" else 0, rtol=0
            )
            for model in MODELS.values():
                np.testing.assert_array_equal(exported >= model.cutoff, scores >= model.cutoff)
            print(f"{key} / {len(scores)} scores checked, maximum absolute error {error:.2g}")
        else:
            for row in grid.itertuples():
                stats = counts(
                    target.to_numpy(dtype=bool),
                    raw.OOF_Raw_Weighted_XGBoost.to_numpy() >= row.Threshold,
                )
                np.testing.assert_allclose(
                    [stats[k] for k in ("tp", "fp", "tn", "fn", "f1")],
                    [row.TP, row.FP, row.TN, row.FN, row.F1],
                    atol=1e-12,
                    rtol=0,
                )
            print(f"{key} / {len(raw)} out-of-fold labels and all {len(grid)} grid points checked")


def intervals(y, first, second):
    rng = np.random.default_rng(2026)
    rows = []
    for _ in range(5000):
        ix = rng.integers(len(y), size=len(y))
        a = counts(y[ix], first[ix])["f1"]
        b = counts(y[ix], second[ix])["f1"]
        rows.append((a, b, b - a))
    return dict(
        zip(
            ["original_f1", "fresh_f1", "fresh_minus_original_f1"],
            np.percentile(rows, [2.5, 97.5], axis=0).T.tolist(),
            strict=True,
        )
    )


def main():
    train, test, labels, actual = source()
    y = actual.to_numpy(dtype=bool)
    cases = pd.DataFrame([example(name) for name in EXAMPLES])
    flags, details = {}, {}
    metrics, profiles, subgroups = [], [], []
    for key, spec in MODELS.items():
        outcomes = review(test, key)
        scores = np.array([r.score for r in outcomes])
        flags[key] = np.array([r.flagged for r in outcomes])
        grid = pd.read_csv(ROOT / "reports" / f"{spec.report_prefix}_grid.csv")
        grid = grid[grid.Method == "Raw_Weighted_XGBoost"]
        best = grid.loc[grid.F1.idxmax()]
        if best.Threshold != spec.cutoff:
            raise ValueError(f"Unexpected validation optimum for {key}")
        if (ROOT / "evidence").is_dir():
            check_exports(key, train, labels, test, actual, scores, grid)
        for cut in sorted({0.50, *(model.cutoff for model in MODELS.values())}):
            c = counts(y, scores >= cut)
            metrics.append(
                dict(
                    model=key,
                    cutoff=cut,
                    default=cut == spec.cutoff,
                    oof_f1=grid.loc[grid.Threshold == cut, "F1"].item(),
                    reviews=c["tp"] + c["fp"],
                    accuracy=(c["tp"] + c["tn"]) / len(y),
                    **c,
                )
            )
        subgroups.extend(dict(model=key, **row) for row in groups(test, y, flags[key]))
        for name, r in zip(EXAMPLES, review(cases, key), strict=True):
            profiles.append(
                dict(
                    model=key,
                    case=name,
                    score=r.score,
                    percentage=f"{r.score:.2%}",
                    band=r.band,
                    flagged=r.flagged,
                    primary=r.suggestions[0]["Recommendation_ID"],
                )
            )
        details[key] = dict(
            primary=Counter(r.suggestions[0]["Recommendation_ID"] for r in outcomes),
            linked=sum(r.suggestions[0]["Priority"] != 99 for r in outcomes),
            bands=Counter(r.band for r in outcomes),
            max_margin_error=max(
                abs(sum(r.contributions.values()) + r.baseline - r.margin) for r in outcomes
            ),
        )
    a, b = flags["original"], flags["fresh"]
    details["overlap"] = {
        label: dict(n=int(mask.sum()), exits=int(y[mask].sum()))
        for label, mask in [
            ("both", a & b),
            ("original_only", a & ~b),
            ("fresh_only", b & ~a),
            ("neither", ~a & ~b),
        ]
    }
    details["paired_95_percent"] = intervals(y, a, b)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    for name, rows in [
        ("model_comparison", metrics),
        ("model_examples", profiles),
        ("model_groups", subgroups),
    ]:
        df = pd.DataFrame(rows)
        expected = ROOT / "reports/audit" / f"{name}.csv"
        df.to_csv(out / f"{name}.csv", index=False)
        if expected.exists():
            pd.testing.assert_frame_equal(df, pd.read_csv(expected), rtol=1e-12, atol=1e-12)
        if name != "model_groups":
            print(df.to_string(index=False))
    report = json.dumps(details, indent=2) + "\n"
    (out / "model_audit.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
