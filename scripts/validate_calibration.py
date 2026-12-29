"""Leakage-aware calibration analysis for weighted XGBoost churn probabilities.

Primary calibration-method comparison:
- Fixed 80/20 stratified split reconstructed with random_state=42.
- Five-fold outer CV on the 80% training partition.
- For each outer fold: raw weighted XGBoost, 5-fold sigmoid calibration,
  and 5-fold isotonic calibration. All preprocessing and fold-specific class
  weights are fitted inside the appropriate training folds.
- Select the calibration method from outer-CV mean Brier score only; the
  holdout is never used to select the calibration method.
- Also report the fixed holdout results for context. IMPORTANT: this benchmark
  holdout was used in earlier model-comparison work, so these figures should be
  treated as retrospective/supplementary rather than pristine confirmatory data.

Outputs: results/calibration_validation_v3/
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Churn_Modelling.csv"
OUTPUT_DIR = ROOT / "results" / "calibration_validation_v3"
SEED = 42
OUTER_FOLDS = 5
INNER_FOLDS = 5
N_BINS = 10
ID_COLUMNS = ["RowNumber", "CustomerId", "Surname"]
CATEGORICAL_FEATURES = ["Geography", "Gender"]
NUMERIC_FEATURES = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


class FoldWeightedXGBClassifier(ClassifierMixin, BaseEstimator):
    """XGBoost wrapper that computes class weight from the data passed to fit."""

    def __init__(
        self,
        weighted: bool = True,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        max_depth: int = 5,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
        n_jobs: int = 2,
    ) -> None:
        self.weighted = weighted
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        y_arr = np.asarray(y, dtype=int)
        n_pos = int(np.sum(y_arr == 1))
        n_neg = int(np.sum(y_arr == 0))
        if n_pos == 0 or n_neg == 0:
            raise ValueError("Both target classes must be present in every fit partition.")
        pos_weight = n_neg / n_pos if self.weighted else 1.0
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            scale_pos_weight=pos_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.model_.fit(X, y_arr)
        self.classes_ = self.model_.classes_
        self.n_features_in_ = getattr(self.model_, "n_features_in_", np.asarray(X).shape[1])
        self.scale_pos_weight_ = float(pos_weight)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def make_base_pipeline(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", make_preprocessor()),
            ("classifier", FoldWeightedXGBClassifier(weighted=True, random_state=seed)),
        ]
    )


def expected_calibration_error(y_true, probs, n_bins: int = N_BINS) -> float:
    """Expected calibration error using fixed-width probability bins."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(y)
    ece = 0.0
    for i in range(n_bins):
        # Include probability 1.0 in the final bin.
        if i == n_bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        if np.any(mask):
            ece += (mask.sum() / total) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def calculate_metrics(y_true, probs) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-8, 1.0 - 1e-8)
    labels = (p >= 0.5).astype(int)
    return {
        "Brier_Score": float(brier_score_loss(y, p)),
        "Log_Loss": float(log_loss(y, p, labels=[0, 1])),
        "ECE_10_Bins": expected_calibration_error(y, p, N_BINS),
        "ROC_AUC": float(roc_auc_score(y, p)),
        "Average_Precision": float(average_precision_score(y, p)),
        "Accuracy_at_0_50": float(accuracy_score(y, labels)),
        "Precision_at_0_50": float(precision_score(y, labels, zero_division=0)),
        "Recall_at_0_50": float(recall_score(y, labels, zero_division=0)),
        "F1_at_0_50": float(f1_score(y, labels, zero_division=0)),
    }


def add_calibration_model(base_pipe: Pipeline, method: str, seed: int) -> CalibratedClassifierCV:
    inner_cv = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
    # CV-derived calibration mapping; the base pipeline is then refit on all data passed
    # to fit(), matching the raw-model training size for a fair raw-vs-calibrated check.
    return CalibratedClassifierCV(
        estimator=base_pipe,
        method=method,
        cv=inner_cv,
        ensemble=False,
        n_jobs=1,
    )


def main() -> int:
    start = time.time()
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    from hashlib import sha256

    if (
        sha256(DATA_PATH.read_bytes()).hexdigest()
        != "3996cd1fa372e0db0cd9c0ebac35bbd4e8e3c65fb942bb010c826e7b1eeef0a0"
    ):
        raise ValueError("Benchmark file mismatch. See dataset instructions in README.md.")
    df = pd.read_csv(DATA_PATH)
    required = set(ID_COLUMNS + CATEGORICAL_FEATURES + NUMERIC_FEATURES + ["Exited"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df["Exited"].isna().any() or df["Exited"].nunique() != 2:
        raise ValueError("Target 'Exited' must be complete and binary.")

    X = df.drop(columns=ID_COLUMNS + ["Exited"])
    y = df["Exited"].astype(int)
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    outer_cv = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    conditions = ["Raw_Weighted_XGBoost", "Sigmoid_Calibrated", "Isotonic_Calibrated"]
    oof_probs = {name: np.full(len(X_train), np.nan, dtype=float) for name in conditions}
    fold_rows: list[dict[str, Any]] = []

    print(f"Dataset: {DATA_PATH}")
    print(f"Training partition: {len(X_train):,}; holdout: {len(X_holdout):,}")
    print("Primary calibration comparison: nested CV within training partition.")
    print("Primary selection metric: mean outer-fold Brier score (lower is better).")
    print(
        "Warning: legacy use of the holdout for earlier model comparison means its results are supplementary."
    )

    for outer_idx, (fit_idx, val_idx) in enumerate(outer_cv.split(X_train, y_train), start=1):
        X_outer_fit, y_outer_fit = X_train.iloc[fit_idx], y_train.iloc[fit_idx]
        X_outer_val, y_outer_val = X_train.iloc[val_idx], y_train.iloc[val_idx]
        print(f"[Outer fold {outer_idx}/{OUTER_FOLDS}] raw model")
        raw_model = make_base_pipeline(SEED + outer_idx)
        raw_model.fit(X_outer_fit, y_outer_fit)
        p_raw = raw_model.predict_proba(X_outer_val)[:, 1]
        oof_probs["Raw_Weighted_XGBoost"][val_idx] = p_raw
        row = {
            "Fold": outer_idx,
            "Method": "Raw_Weighted_XGBoost",
            **calculate_metrics(y_outer_val, p_raw),
        }
        fold_rows.append(row)

        for method, name in [
            ("sigmoid", "Sigmoid_Calibrated"),
            ("isotonic", "Isotonic_Calibrated"),
        ]:
            print(
                f"[Outer fold {outer_idx}/{OUTER_FOLDS}] {method} calibration (inner {INNER_FOLDS}-fold)"
            )
            calibrated = add_calibration_model(
                make_base_pipeline(SEED + outer_idx), method, SEED + 100 + outer_idx
            )
            calibrated.fit(X_outer_fit, y_outer_fit)
            p_cal = calibrated.predict_proba(X_outer_val)[:, 1]
            oof_probs[name][val_idx] = p_cal
            fold_rows.append(
                {"Fold": outer_idx, "Method": name, **calculate_metrics(y_outer_val, p_cal)}
            )

    if any(np.isnan(p).any() for p in oof_probs.values()):
        raise RuntimeError("At least one training record lacks an outer-fold probability.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(
        OUTPUT_DIR / "calibration_outer_fold_results.csv", index=False, float_format="%.17g"
    )

    metric_cols = [
        "Brier_Score",
        "Log_Loss",
        "ECE_10_Bins",
        "ROC_AUC",
        "Average_Precision",
        "Accuracy_at_0_50",
        "Precision_at_0_50",
        "Recall_at_0_50",
        "F1_at_0_50",
    ]
    summary_rows = []
    for method in conditions:
        sub = fold_df[fold_df["Method"] == method]
        row: dict[str, Any] = {"Method": method, "Folds": int(sub["Fold"].nunique())}
        for metric in metric_cols:
            row[f"{metric}_Mean"] = float(sub[metric].mean())
            row[f"{metric}_SD"] = float(sub[metric].std(ddof=1))
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    summary_df["OOF_Brier_Score"] = [brier_score_loss(y_train, oof_probs[m]) for m in conditions]
    summary_df["OOF_Log_Loss"] = [
        log_loss(y_train, np.clip(oof_probs[m], 1e-8, 1 - 1e-8), labels=[0, 1]) for m in conditions
    ]
    summary_df["OOF_ECE_10_Bins"] = [
        expected_calibration_error(y_train, oof_probs[m]) for m in conditions
    ]
    summary_df.to_csv(OUTPUT_DIR / "calibration_cv_summary.csv", index=False, float_format="%.17g")

    # Select the calibration method exclusively from nested outer-CV mean Brier score.
    calibrated_candidates = summary_df[
        summary_df["Method"].isin(["Sigmoid_Calibrated", "Isotonic_Calibrated"])
    ]
    selected_method_name = str(
        calibrated_candidates.sort_values(["Brier_Score_Mean", "Log_Loss_Mean"]).iloc[0]["Method"]
    )

    # Save OOF probability vector for subsequent plots/reproducibility.
    oof_frame = pd.DataFrame(
        {
            "Original_Row_Index": X_train.index.to_numpy(),
            "Actual_Exited": y_train.to_numpy(),
            "OOF_Raw_Weighted_XGBoost": oof_probs["Raw_Weighted_XGBoost"],
            "OOF_Sigmoid_Calibrated": oof_probs["Sigmoid_Calibrated"],
            "OOF_Isotonic_Calibrated": oof_probs["Isotonic_Calibrated"],
        }
    )
    oof_frame.to_csv(
        OUTPUT_DIR / "calibration_oof_probabilities.csv", index=False, float_format="%.17g"
    )

    # Fit final variants on training data only and report test diagnostics. Do not choose
    # a calibration method based on the holdout; selection was made using outer CV above.
    print("Fitting final training-only variants for supplementary holdout diagnostics...")
    raw_final = make_base_pipeline(SEED)
    raw_final.fit(X_train, y_train)
    holdout_probs: dict[str, np.ndarray] = {
        "Raw_Weighted_XGBoost": raw_final.predict_proba(X_holdout)[:, 1]
    }
    final_models: dict[str, Any] = {"Raw_Weighted_XGBoost": raw_final}
    for method, name in [("sigmoid", "Sigmoid_Calibrated"), ("isotonic", "Isotonic_Calibrated")]:
        calibrated_final = add_calibration_model(make_base_pipeline(SEED), method, SEED + 200)
        calibrated_final.fit(X_train, y_train)
        holdout_probs[name] = calibrated_final.predict_proba(X_holdout)[:, 1]
        final_models[name] = calibrated_final

    holdout_rows = []
    for name in conditions:
        holdout_rows.append({"Method": name, **calculate_metrics(y_holdout, holdout_probs[name])})
    pd.DataFrame(holdout_rows).to_csv(
        OUTPUT_DIR / "calibration_holdout_results.csv", index=False, float_format="%.17g"
    )
    holdout_prob_frame = pd.DataFrame(
        {
            "Original_Row_Index": X_holdout.index.to_numpy(),
            "Actual_Exited": y_holdout.to_numpy(),
            **{f"Holdout_{name}": p for name, p in holdout_probs.items()},
        }
    )
    holdout_prob_frame.to_csv(
        OUTPUT_DIR / "calibration_holdout_probabilities.csv", index=False, float_format="%.17g"
    )

    # Reliability diagrams: outer-CV OOF predictions are primary; holdout is supplementary.
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    for name in conditions:
        frac_pos, mean_pred = calibration_curve(
            y_train, oof_probs[name], n_bins=N_BINS, strategy="uniform"
        )
        ax.plot(mean_pred, frac_pos, marker="o", linewidth=1.6, label=name.replace("_", " "))
    ax.set_xlabel("Mean predicted churn probability")
    ax.set_ylabel("Observed churn frequency")
    ax.set_title("Outer-CV calibration curves (training partition)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "calibration_curve_outer_cv.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    for name in conditions:
        frac_pos, mean_pred = calibration_curve(
            y_holdout, holdout_probs[name], n_bins=N_BINS, strategy="uniform"
        )
        ax.plot(mean_pred, frac_pos, marker="o", linewidth=1.6, label=name.replace("_", " "))
    ax.set_xlabel("Mean predicted churn probability")
    ax.set_ylabel("Observed churn frequency")
    ax.set_title("Holdout calibration curves (supplementary diagnostics)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "calibration_curve_holdout_supplementary.png", dpi=180)
    plt.close(fig)

    metadata = {
        "dataset": DATA_PATH.name,
        "rows": len(df),
        "columns": int(df.shape[1]),
        "split": {"test_size": 0.20, "random_state": SEED, "stratified": True},
        "primary_evaluation": "5-fold outer CV on 80% training partition; each calibration model uses 5-fold inner CV within the outer training partition",
        "methods": conditions,
        "calibration_method_selection": {
            "primary_metric": "mean outer-fold Brier_Score (lower is better)",
            "tie_breaker": "mean outer-fold Log_Loss (lower is better)",
            "selected_method": selected_method_name,
            "holdout_used_for_selection": False,
        },
        "ece_definition": f"Expected calibration error with {N_BINS} fixed-width probability bins (0.0-1.0)",
        "important_holdout_caveat": "The fixed 20% split has been used in earlier model-comparison work in this project. This script does not use holdout results to select a calibrator, but holdout outputs must be described as supplementary/retrospective, not as a pristine independent confirmatory evaluation.",
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "runtime_seconds": round(time.time() - start, 2),
    }
    with open(OUTPUT_DIR / "calibration_validation_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nCALIBRATION OUTER-CV SUMMARY (primary evidence)")
    cols = [
        "Method",
        "Brier_Score_Mean",
        "Log_Loss_Mean",
        "ECE_10_Bins_Mean",
        "ROC_AUC_Mean",
        "Average_Precision_Mean",
    ]
    print(summary_df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nCV-selected calibrator (do not select from holdout): {selected_method_name}")
    print("\nHOLDOUT RESULTS (supplementary only; not used for method selection)")
    print(
        pd.DataFrame(holdout_rows)[
            ["Method", "Brier_Score", "Log_Loss", "ECE_10_Bins", "ROC_AUC", "Average_Precision"]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )
    print(f"\nSaved calibration outputs to: {OUTPUT_DIR}")
    print(f"Runtime: {metadata['runtime_seconds']} seconds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
