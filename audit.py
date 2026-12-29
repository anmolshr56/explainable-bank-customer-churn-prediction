"""Rebuild the descriptive holdout results from the shipped booster and source data."""

import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd
from engine import CUT, ROOT, SPEC, review
from recommendations import generate_recommendations
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

SHA256 = "3996cd1fa372e0db0cd9c0ebac35bbd4e8e3c65fb942bb010c826e7b1eeef0a0"


def source():
    path = ROOT / "Churn_Modelling.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the unmodified benchmark CSV. See README.md for the source.")
    data = pd.read_csv(path)
    if (
        data.shape != (10000, 14)
        or data.isna().any().any()
        or data.CustomerId.nunique() != len(data)
    ):
        raise ValueError("Invalid dataset shape, missing values or repeated customer IDs.")
    return train_test_split(
        data[SPEC["columns"]], data.Exited, test_size=0.2, stratify=data.Exited, random_state=42
    )


def counts(y, selected):
    tp = int(np.sum(y & selected))
    fp = int(np.sum(~y & selected))
    fn = int(np.sum(y & ~selected))
    tn = int(np.sum(~y & ~selected))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp),
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "fpr": fp / (fp + tn),
    }


def bootstrap(y, score):
    rng = np.random.default_rng(2026)
    rows = []
    for _ in range(5000):
        ix = rng.integers(len(y), size=len(y))
        a = counts(y[ix], score[ix] >= CUT)
        b = counts(y[ix], score[ix] >= 0.50)
        rows.append([a["f1"], a["recall"], a["precision"], a["f1"] - b["f1"]])
    return dict(
        zip(
            ["f1", "recall", "precision", "delta_f1"],
            np.percentile(rows, [2.5, 97.5], axis=0).T.tolist(),
        )
    )


def groups(frame, y, flags):
    age = frame.Age.to_numpy()
    masks = {
        "18-29": age < 30,
        "30-39": (age >= 30) & (age < 40),
        "40-49": (age >= 40) & (age < 50),
        "50+": age >= 50,
    }
    for col in ["Gender", "Geography"]:
        for level in SPEC["categorical"][col]:
            masks[level] = frame[col].to_numpy() == level
    for label, mask in masks.items():
        r = counts(y[mask], flags[mask])
        for metric, key, total in [
            ("recall", "tp", r["tp"] + r["fn"]),
            ("fpr", "fp", r["fp"] + r["tn"]),
        ]:
            ci = binomtest(r[key], total).proportion_ci(method="wilson")
            r[metric + "_low"], r[metric + "_high"] = ci.low, ci.high
        yield dict(group=label, n=int(mask.sum()), exits=int(sum(y[mask])), **r)


def main():
    _, frame, _, actual = source()
    y = actual.to_numpy(dtype=bool)
    results = review(frame)
    scores = np.array([r.score for r in results])
    flags = scores >= CUT
    base = counts(y, flags)
    if [base[k] for k in ("tn", "fp", "fn", "tp")] != [1382, 211, 129, 278]:
        raise RuntimeError("The model does not reproduce the original holdout counts.")
    labels = [r.suggestions[0]["Recommendation_ID"] for r in results]
    sensitivity = {}
    rows = frame.to_dict("records")
    for k, mass in [(2, 0.1), (3, 0.05), (3, 0.1), (3, 0.15), (4, 0.1)]:
        linked = 0
        for profile, r in zip(rows, results, strict=True):
            if r.score >= CUT:
                items, _ = generate_recommendations(
                    profile, r.contributions, 1, r.score, CUT, top_k=k, min_share=mass
                )
                linked += int(items[0]["Priority"] != 99)
        sensitivity[f"top {k}, share {mass:.0%}"] = linked
    attr = pd.DataFrame([r.contributions for r in results])
    error = max(abs(sum(r.contributions.values()) + r.baseline - r.margin) for r in results)
    summary = {
        "at_055": base,
        "at_050": counts(y, scores >= 0.5),
        "intervals": bootstrap(y, scores),
        "auc": roc_auc_score(y, scores),
        "ap": average_precision_score(y, scores),
        "primary": Counter(labels),
        "bands": Counter(r.band for r in results),
        "triggers": Counter(a["Trigger"] for r in results for a in r.suggestions),
        "max_margin_error": error,
        "linked_cases": sensitivity,
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(groups(frame, y, flags)).to_csv(out / "groups.csv", index=False)
    attr.abs().mean().sort_values(ascending=False).to_csv(
        out / "importance.csv", header=["mean_abs"]
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
