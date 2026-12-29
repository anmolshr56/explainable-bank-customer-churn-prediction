"""Evaluate threshold selection inside each outer training fold.

Run from the project root. This experiment never scores the old holdout.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from validate_calibration import make_base_pipeline

ROOT = Path(__file__).resolve().parents[1]
GRID = np.arange(20, 71, 5) / 100


def best_cutoff(y, p):
    def key(t):
        prediction = p >= t
        return (
            f1_score(y, prediction),
            precision_score(y, prediction, zero_division=0),
            -abs(t - 0.50),
        )

    return max(GRID, key=key)


def main():
    df = pd.read_csv(ROOT / "Churn_Modelling.csv")
    features = df.drop(columns=["RowNumber", "CustomerId", "Surname", "Exited"])
    x, _, y, _ = train_test_split(
        features, df.Exited, test_size=0.2, stratify=df.Exited, random_state=42
    )
    outer = StratifiedKFold(5, shuffle=True, random_state=42)
    records = []
    for fold, (train, valid) in enumerate(outer.split(x, y), 1):
        inner = StratifiedKFold(5, shuffle=True, random_state=142 + fold)
        for weighted in [False, True]:
            clf = make_base_pipeline(42 + fold)
            clf.set_params(classifier__weighted=weighted, classifier__n_jobs=2)
            a, b = x.iloc[train], y.iloc[train]
            scores = cross_val_predict(clf, a, b, cv=inner, method="predict_proba")[:, 1]
            cutoff = best_cutoff(b, scores)
            clf.fit(a, b)
            outer_scores = clf.predict_proba(x.iloc[valid])[:, 1]
            actual = y.iloc[valid]
            for policy, t in [("fixed", 0.5), ("inner", cutoff)]:
                flag = outer_scores >= t
                tn, fp, fn, tp = confusion_matrix(actual, flag).ravel()
                records.append(
                    {
                        "fold": fold,
                        "weighted": weighted,
                        "policy": policy,
                        "threshold": t,
                        "tn": tn,
                        "fp": fp,
                        "fn": fn,
                        "tp": tp,
                        "reviews": tp + fp,
                        "precision": precision_score(actual, flag),
                        "recall": recall_score(actual, flag),
                        "f1": f1_score(actual, flag),
                    }
                )
    table = pd.DataFrame(records)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "nested_thresholds.csv", index=False)
    print(table.groupby(["weighted", "policy"])[["precision", "recall", "f1"]].mean())
    print(table.groupby(["weighted", "policy"])[["tn", "fp", "fn", "tp", "reviews"]].sum())
    print(
        table[table.policy == "inner"].pivot(index="fold", columns="weighted", values="threshold")
    )


if __name__ == "__main__":
    main()
