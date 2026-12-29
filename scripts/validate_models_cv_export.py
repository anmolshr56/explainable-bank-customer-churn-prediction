"""Consistent five-fold validation for banking churn models, with OOF prediction export.

Runs on the fixed 80/20 stratified split used by the project. The final
20% holdout is created only to define the training population; this script
uses only the 80% training partition for five-fold cross-validation.

Models: Logistic Regression, Random Forest, XGBoost, and ANN.
Conditions: unweighted and class-weighted, using the same outer CV folds.

Usage (from project root):
    python scripts/validate_models_cv_export.py
    python scripts/validate_models_cv_export.py --skip-ann  # smoke test only
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Churn_Modelling.csv"
RESULTS_DIR = ROOT / "results" / "validation_v2"
SEED = 42
N_SPLITS = 5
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
METRICS = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "Average_Precision"]


def build_preprocessor() -> ColumnTransformer:
    """Create a fresh preprocessor to be fitted only on the current fold's train data."""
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


def build_sklearn_model(name: str, weighted: bool, fold_seed: int):
    if name == "Logistic Regression":
        return LogisticRegression(
            max_iter=2000,
            class_weight="balanced" if weighted else None,
            random_state=fold_seed,
        )
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced" if weighted else None,
            random_state=fold_seed,
            n_jobs=2,
        )
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=1.0,  # replaced with fold-specific ratio below
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=fold_seed,
            n_jobs=2,
        )
    raise ValueError(f"Unsupported sklearn model: {name}")


def build_ann(input_dim: int, seed: int):
    """Build a fresh ANN; TensorFlow is imported only when ANN validation is requested."""
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required for the full validation run. Activate the project's "
            "working .venv and install the required research dependencies, then rerun this script. "
            "Use --skip-ann only for a classical-model smoke test; do not use that partial output "
            "as the final four-model comparison."
        ) from exc

    tf.keras.utils.set_random_seed(seed)
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy")],
    )
    return model


def evaluate_probabilities(y_true: pd.Series | np.ndarray, probs: np.ndarray) -> dict[str, float]:
    predictions = (probs >= 0.5).astype(int)
    return {
        "Accuracy": float(accuracy_score(y_true, predictions)),
        "Precision": float(precision_score(y_true, predictions, zero_division=0)),
        "Recall": float(recall_score(y_true, predictions, zero_division=0)),
        "F1": float(f1_score(y_true, predictions, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true, probs)),
        "Average_Precision": float(average_precision_score(y_true, probs)),
    }


def class_weight_dict(y: pd.Series | np.ndarray) -> dict[int, float]:
    counts = pd.Series(np.asarray(y, dtype=int)).value_counts().to_dict()
    if 0 not in counts or 1 not in counts:
        raise ValueError("A training fold must contain both target classes.")
    total = len(y)
    return {0: total / (2.0 * counts[0]), 1: total / (2.0 * counts[1])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-ann",
        action="store_true",
        help="Skip ANN for a smoke test only; output will be partial and not publication-ready.",
    )
    args = parser.parse_args()

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    from hashlib import sha256

    if (
        sha256(DATA_PATH.read_bytes()).hexdigest()
        != "3996cd1fa372e0db0cd9c0ebac35bbd4e8e3c65fb942bb010c826e7b1eeef0a0"
    ):
        raise ValueError("Benchmark file mismatch. See dataset instructions in README.md.")
    df = pd.read_csv(DATA_PATH)
    required_columns = set(ID_COLUMNS + CATEGORICAL_FEATURES + NUMERIC_FEATURES + ["Exited"])
    missing = sorted(required_columns - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df["Exited"].isna().any():
        raise ValueError("Target column 'Exited' contains missing values.")
    if df["Exited"].nunique() != 2:
        raise ValueError("Expected a binary 'Exited' target with two classes.")

    X = df.drop(columns=ID_COLUMNS + ["Exited"])
    y = df["Exited"].astype(int)
    X_train, _X_holdout, y_train, _y_holdout = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    model_names = ["Logistic Regression", "Random Forest", "XGBoost"]
    if not args.skip_ann:
        # Preflight the TensorFlow dependency before expensive model fits begin.
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError(
                "TensorFlow is not installed in this Python environment. Activate the project's "
                ".venv and install requirements before the full run; --skip-ann is only for a "
                "non-final classical-model smoke test."
            ) from exc
        model_names = model_names + ["ANN"]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fold_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    start_all = time.time()

    print(f"Dataset: {DATA_PATH}")
    print(
        f"Rows: {len(df):,}; training partition: {len(X_train):,}; reserved holdout: {len(_X_holdout):,}"
    )
    print(f"CV: {N_SPLITS}-fold StratifiedKFold, shuffle=True, random_state={SEED}")
    print(f"Models: {', '.join(model_names)}")
    print("Decision threshold for CV metrics: 0.50 (common threshold across models)")
    print("Weighted/unweighted models use identical outer fold indices.")

    for fold_num, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train), start=1):
        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]
        X_fold_val = X_train.iloc[val_idx]
        y_fold_val = y_train.iloc[val_idx]
        fold_pos = int((y_fold_train == 1).sum())
        fold_neg = int((y_fold_train == 0).sum())
        fold_scale_pos_weight = fold_neg / fold_pos

        preprocessor = build_preprocessor()
        X_fold_train_t = preprocessor.fit_transform(X_fold_train)
        X_fold_val_t = preprocessor.transform(X_fold_val)

        for weighted in (False, True):
            condition = "Weighted" if weighted else "Unweighted"
            for model_name in model_names:
                seed = SEED + fold_num
                print(f"[Fold {fold_num}/{N_SPLITS}] {condition}: {model_name}")

                if model_name == "ANN":
                    import tensorflow as tf
                    from tensorflow import keras

                    # Early stopping uses an internal validation split from the outer
                    # training fold. The outer validation fold remains untouched.
                    tf.keras.utils.set_random_seed(seed)
                    model = build_ann(X_fold_train_t.shape[1], seed)
                    callbacks = [
                        keras.callbacks.EarlyStopping(
                            monitor="val_loss", patience=8, restore_best_weights=True
                        )
                    ]
                    kwargs = {"class_weight": class_weight_dict(y_fold_train)} if weighted else {}
                    history = model.fit(
                        X_fold_train_t,
                        y_fold_train.to_numpy(),
                        validation_split=0.20,
                        epochs=50,
                        batch_size=32,
                        callbacks=callbacks,
                        verbose=0,
                        shuffle=True,
                        **kwargs,
                    )
                    probs = model.predict(X_fold_val_t, verbose=0).ravel()
                    del model
                    tf.keras.backend.clear_session()
                    epochs_used = len(history.history.get("loss", []))
                else:
                    model = build_sklearn_model(model_name, weighted, seed)
                    if model_name == "XGBoost" and weighted:
                        model.set_params(scale_pos_weight=fold_scale_pos_weight)
                    model.fit(X_fold_train_t, y_fold_train)
                    probs = model.predict_proba(X_fold_val_t)[:, 1]
                    epochs_used = None

                probs = np.asarray(probs, dtype=float).ravel()
                metrics = evaluate_probabilities(y_fold_val, probs)

                # Preserve one out-of-fold probability per training observation,
                # for each model and weighting condition. These are needed to
                # construct pooled precision-recall curves without inventing data.
                for source_index, actual, probability in zip(
                    X_fold_val.index.to_numpy(),
                    y_fold_val.to_numpy(dtype=int),
                    probs,
                ):
                    oof_rows.append(
                        {
                            "Source_Index": int(source_index),
                            "Fold": fold_num,
                            "Model": model_name,
                            "Condition": condition,
                            "Actual_Exited": int(actual),
                            "Predicted_Probability": float(probability),
                        }
                    )

                fold_rows.append(
                    {
                        "Fold": fold_num,
                        "Model": model_name,
                        "Condition": condition,
                        "Train_Records": len(train_idx),
                        "Validation_Records": len(val_idx),
                        "Train_Churn_Count": fold_pos,
                        "Train_NonChurn_Count": fold_neg,
                        "XGB_Scale_Pos_Weight": fold_scale_pos_weight
                        if (model_name == "XGBoost" and weighted)
                        else np.nan,
                        "ANN_Epochs": epochs_used,
                        **metrics,
                    }
                )

    folds = pd.DataFrame(fold_rows)
    folds_path = RESULTS_DIR / "cv_fold_results.csv"
    folds.to_csv(folds_path, index=False)

    # Separate prediction-level export for PR curves and related diagnostics.
    oof_predictions = pd.DataFrame(oof_rows)
    expected_rows = len(X_train) * len(model_names) * 2
    if len(oof_predictions) != expected_rows:
        raise RuntimeError(
            f"OOF prediction export has {len(oof_predictions)} rows; expected {expected_rows}."
        )
    oof_path = RESULTS_DIR / "cv_oof_predictions.csv"
    oof_predictions.to_csv(oof_path, index=False, float_format="%.17g")

    summary_rows = []
    for (model, condition), group in folds.groupby(["Model", "Condition"], sort=False):
        row: dict[str, Any] = {
            "Model": model,
            "Condition": condition,
            "Folds": int(group["Fold"].nunique()),
        }
        for metric in METRICS:
            row[f"{metric}_Mean"] = float(group[metric].mean())
            row[f"{metric}_SD"] = float(group[metric].std(ddof=1))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary_path = RESULTS_DIR / "cv_summary_results.csv"
    summary.to_csv(summary_path, index=False)

    metadata = {
        "dataset": "Churn_Modelling.csv",
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "target": "Exited",
        "train_test_split": {"test_size": 0.20, "random_state": SEED, "stratify": True},
        "cv": {
            "type": "StratifiedKFold",
            "n_splits": N_SPLITS,
            "shuffle": True,
            "random_state": SEED,
        },
        "cv_operating_threshold": 0.5,
        "conditions": ["Unweighted", "Weighted"],
        "models_evaluated": model_names,
        "weighted_xgboost_scale_pos_weight": "Calculated separately from each outer-fold training partition",
        "preprocessing": "A fresh ColumnTransformer is fitted on each outer-fold training partition only",
        "holdout_usage": "The fixed 20% holdout was not evaluated or used for selection by this script",
        "skip_ann": bool(args.skip_ann),
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "runtime_seconds": round(time.time() - start_all, 2),
        "note": "When --skip-ann is used, this is a smoke-test run only and must not be presented as the final four-model comparison.",
    }
    import xgboost

    metadata["versions"]["xgboost"] = xgboost.__version__
    if not args.skip_ann:
        import tensorflow as tf

        metadata["versions"]["tensorflow"] = tf.__version__
    metadata_path = RESULTS_DIR / "cv_run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nCROSS-VALIDATION SUMMARY")
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved fold results: {folds_path}")
    print(f"Saved OOF predictions: {oof_path}")
    print(f"Saved summary:      {summary_path}")
    print(f"Saved metadata:     {metadata_path}")
    print(f"Runtime:            {metadata['runtime_seconds']} seconds")
    if args.skip_ann:
        print("\nWARNING: ANN was skipped. Do not use these partial results in the paper.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
