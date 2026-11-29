<div align="center">

# An Explainable Framework for Bank Customer Churn Prediction

### Calibration Analysis, Threshold Selection, and Retention Decision Support

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20Application-FF4B4B?logo=streamlit&logoColor=white)](https://explainable-bank-customer-churn-prediction.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.65.0-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-189FDD)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-6C3FC5)](https://shap.readthedocs.io/)
[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-5%20passing-2EA44F)](tests/test_recommendations.py)

**An explainable machine-learning framework for bank customer churn prediction and retention decision support.**

[Live Application](https://explainable-bank-customer-churn-prediction.streamlit.app/) · [GitHub Repository](https://github.com/anmolshr56/explainable-bank-customer-churn-prediction) · [Research Results](#research-results) · [Run Locally](#run-locally)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Live Application](#live-application)
- [Research Workflow](#research-workflow)
- [Research Results](#research-results)
- [Model and Interpretation Notes](#model-and-interpretation-notes)
- [Limitations and Responsible Use](#limitations-and-responsible-use)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Run Locally](#run-locally)
- [Run the Checks](#run-the-checks)
- [Dataset](#dataset)
- [Project Authors](#project-authors)

---

## Overview

This research project develops an explainable framework for estimating bank-customer churn risk, analysing the factors behind model outputs, and supporting retention decisions. It brings together a class-weighted XGBoost model, calibration experiments, decision-threshold analysis, SHAP explanations, and rule-based retention recommendations.

An interactive Streamlit application demonstrates the prediction and explanation workflow for an individual customer profile.

### At a Glance

| | |
|:--|:--|
| **Problem** | Binary churn prediction for bank customers (churn rate 20.37%) |
| **Data** | Bank Customer Churn Modeling dataset: 10,000 records, 14 columns, ten customer attributes after removing identifiers |
| **Models compared** | Logistic Regression, Random Forest, XGBoost, and an Artificial Neural Network, each with and without class weighting (stratified five-fold cross-validation) |
| **Selected model** | Class-weighted XGBoost |
| **Decision threshold** | 0.55, selected from out-of-fold predictions |
| **Explainability** | SHAP (TreeSHAP), global importance and per-customer explanations |
| **Decision support** | Deterministic, transparent retention suggestions linked to SHAP drivers |
| **Interface** | Streamlit application |

### Research Questions

1. How do four model families compare with and without class weighting?
2. How does an out-of-fold decision threshold change the performance of the weighted XGBoost model relative to the conventional 0.50?
3. How do raw, sigmoid-calibrated, and isotonic-calibrated scores compare in reliability?
4. How can SHAP explanations be linked to transparent, rule-based retention suggestions, and how consistent are the resulting rules?

## Key Features

- **Churn prediction:** class-weighted XGBoost pipeline for customer-level churn-risk scoring.
- **Model comparison:** four model families evaluated with and without class weighting under stratified five-fold cross-validation.
- **Calibration analysis:** comparison of raw model scores with sigmoid and isotonic calibration experiments.
- **Threshold selection:** analysis of decision cutoffs on their corresponding score scales.
- **Explainability:** SHAP contributions to help interpret the features influencing an individual model output.
- **Retention decision support:** transparent, rule-based recommendations linked to selected positive SHAP drivers.
- **Interactive application:** Streamlit interface for customer inputs, prediction results, explanations, and recommendations.
- **Verifiable design:** unit-tested recommendation logic and a project verification script.

## Live Application

**[Launch the Explainable Bank Customer Churn Prediction App](https://explainable-bank-customer-churn-prediction.streamlit.app/)**

The deployed application loads the saved model pipeline included in this repository. Users do not need to upload or provide a training dataset to use the application. If the application has been idle, it may take a short while to start.

### How to Use the Application

1. Enter the customer attributes: `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, and `EstimatedSalary`.
2. Review the model score, the predicted class, and the risk band.
3. Inspect the SHAP explanation to see which features pushed the model output towards or away from churn.
4. Read the rule-based retention suggestions linked to the main positive SHAP drivers.

### Risk Bands

| Band | Model score | Note |
|:--|:--|:--|
| Below threshold | below 0.55 | Not classified as a churn case |
| Medium | 0.55 to below 0.75 | Classified as a churn case |
| High | 0.75 or above | Display boundary only |

The 0.55 value is the selected decision threshold. The 0.75 value is a display boundary chosen for presentation and has not been optimised or independently validated.

## Research Workflow

```mermaid
flowchart LR
    A["Bank Customer Churn dataset<br/>10,000 records"] --> B["Preprocessing and<br/>stratified 80/20 split"]
    B --> C["Model comparison<br/>LR, RF, XGBoost, ANN<br/>with and without class weighting<br/>5-fold cross-validation"]
    C --> D["Class-weighted XGBoost"]
    D --> E["Out-of-fold threshold<br/>selection: 0.55"]
    D --> F["Calibration experiment<br/>sigmoid and isotonic<br/>not deployed"]
    E --> G["SHAP explanations"]
    G --> H["Rule-based retention<br/>recommendations"]
    H --> I["Streamlit decision-support<br/>application"]
```

## Research Results

### Dataset and Evaluation Protocol

- **Data:** 10,000 records and 14 columns; 2,037 customers churned (20.37%). `RowNumber`, `CustomerId`, and `Surname` were excluded, leaving ten customer attributes. No missing values or duplicate records were found.
- **Split:** stratified 80/20 split with random seed 42, giving 8,000 training records and a 2,000-record holdout (407 churners).
- **Preprocessing:** `Geography` and `Gender` one-hot encoded and the numerical and binary attributes standardised, giving 13 model inputs. All transformations were fitted on training data only.
- **Validation:** stratified five-fold cross-validation on the training partition.
- **Metrics:** accuracy, precision, recall, F1-score, ROC-AUC, and Average Precision (reported as PR-AUC in the project artefacts).

### Model Comparison

Five-fold cross-validation results (fold means):

| Model | Class weighting | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|:--|:--:|--:|--:|--:|--:|--:|--:|
| Logistic Regression | No | 0.811 | 0.597 | 0.214 | 0.315 | 0.763 | 0.469 |
| Random Forest | No | 0.858 | 0.747 | 0.455 | 0.565 | 0.850 | 0.668 |
| XGBoost | No | 0.862 | 0.749 | 0.486 | 0.589 | 0.863 | 0.698 |
| Neural Network | No | 0.858 | 0.739 | 0.466 | 0.571 | 0.854 | 0.682 |
| Logistic Regression | Yes | 0.708 | 0.380 | 0.686 | 0.489 | 0.766 | 0.457 |
| Random Forest | Yes | 0.841 | 0.612 | 0.596 | 0.603 | 0.849 | 0.652 |
| **XGBoost** | **Yes** | 0.819 | 0.543 | 0.702 | **0.612** | 0.860 | 0.692 |
| Neural Network | Yes | 0.786 | 0.483 | 0.745 | 0.586 | 0.852 | 0.676 |

Key observations:

- Class weighting raised recall for every model but lowered precision and accuracy.
- Weighted XGBoost achieved the highest F1-score among the weighted models (0.6117) with a recall of 0.7018.
- Class weighting did not improve ranking quality: for XGBoost, ROC-AUC and PR-AUC were 0.8628 and 0.6978 without weighting, and 0.8597 and 0.6923 with it.

### Decision Threshold

Out-of-fold predictions of the weighted XGBoost model were evaluated at thresholds from 0.20 to 0.70 in steps of 0.05. The out-of-fold F1-score peaked at **0.6192 at a threshold of 0.55** (0.6121 at 0.50 and 0.6189 at 0.65). Because the F1-scores between 0.55 and 0.65 are nearly identical, 0.55 should be read as a reasonable operating point rather than a uniquely optimal one. The threshold was fixed before the holdout comparison.

### Holdout Performance

The recorded holdout evaluation for the class-weighted XGBoost model is:

| Metric | Result |
|:--|--:|
| Accuracy | 0.8300 |
| Precision | 0.5685 |
| Recall | 0.6830 |
| F1-score | 0.6205 |
| ROC-AUC | 0.8611 |
| PR-AUC | 0.7068 |

These values are reported from the evaluation artefacts maintained with the project and should be interpreted in the context of the documented model-selection and validation procedure.

Comparison of the two thresholds on the holdout:

| Metric | Threshold 0.50 | Threshold 0.55 |
|:--|--:|--:|
| Accuracy | 0.8130 | 0.8300 |
| Precision | 0.5302 | 0.5685 |
| Recall | 0.7125 | 0.6830 |
| F1-score | 0.6080 | 0.6205 |
| Customers flagged | 27.35% | 24.45% |

At 0.55, the holdout confusion matrix contains 278 true positives, 211 false positives, 129 false negatives, and 1,382 true negatives. A percentile bootstrap (5,000 resamples) gave 95% confidence intervals of 0.5825 to 0.6564 for the F1-score and 0.6377 to 0.7271 for recall.

> **Note:** the same 2,000 holdout records were used in earlier model comparisons, so these results are retrospective evidence and not an independent confirmation.

### Calibration Experiment

Raw weighted XGBoost scores were compared with sigmoid and isotonic calibration using outer five-fold cross-validation:

| Score variant | Brier score | Log loss | ECE | ROC-AUC | PR-AUC | Best threshold |
|:--|--:|--:|--:|--:|--:|--:|
| Raw weighted XGBoost | 0.1281 | 0.4038 | 0.1238 | 0.8597 | 0.6923 | 0.55 |
| Sigmoid | 0.1057 | 0.3480 | 0.0289 | 0.8597 | 0.6923 | 0.35 |
| Isotonic | 0.1041 | 0.3481 | 0.0159 | 0.8587 | 0.6775 | 0.30 |

Isotonic calibration gave the lowest Brier score and expected calibration error (ECE) but lowered PR-AUC, and the best out-of-fold F1-scores after threshold search were almost identical (0.6181 to 0.6196). Calibration therefore improved the reliability of the scores rather than the thresholded classification, and the calibrated variants were not deployed.

### Explainability

Global importance is the mean absolute SHAP value over the 2,000 holdout records (raw-margin scale). The most influential features were:

| Rank | Feature | Mean \|SHAP\| |
|:--:|:--|--:|
| 1 | Age | 0.9158 |
| 2 | NumOfProducts | 0.8265 |
| 3 | IsActiveMember | 0.4310 |
| 4 | Balance | 0.3002 |
| 5 | Gender = Female | 0.2411 |
| 6 | Geography = Germany | 0.1977 |

### Retention Recommendation Layer

The recommendation layer is deterministic. Only customers with a score of at least 0.55 receive feature-based suggestions. A feature is eligible only if it is among the three largest positive SHAP contributors and supplies at least 10% of the total positive contribution; at most three suggestions are returned, ranked by SHAP contribution.

| Condition | Suggestion |
|:--|:--|
| Score below 0.55 | Routine engagement monitoring |
| `IsActiveMember` = 0 (eligible) | Engagement outreach |
| `NumOfProducts` ≥ 3 (eligible) | Product portfolio review |
| `Balance` > 0 (eligible) | Relationship-focused service |
| `Tenure` ≤ 2 (eligible) | Early relationship support |
| No eligible rule, score ≥ 0.75 | Priority retention review |
| No eligible rule, 0.55 ≤ score < 0.75 | Targeted retention review |

The layer was audited on all 2,000 holdout records: 1,511 customers (75.55%) fell below the threshold, and of the 489 flagged customers, 355 (72.6%) received a feature-linked suggestion while 134 received a fallback suggestion. Three functional test cases produced the expected suggestions (scores of 38.77%, 60.38%, and 97.62%), and five unit tests cover zero-balance suppression, filtering of very small tenure contributions, SHAP ordering, the below-threshold label, and risk-band boundaries.

These checks show rule coverage and internal consistency. They do not show that a suggestion would change customer behaviour. The 0.75 boundary, the top-three limit, and the 10% requirement are design heuristics, not optimised values.

## Model and Interpretation Notes

- The **deployed application** uses the saved raw class-weighted XGBoost pipeline and a **0.55 decision threshold**. Its displayed score is labelled uncalibrated.
- The research artefacts separately record calibration experiments. Isotonic calibration was selected in the recorded cross-validation analysis, with a **0.30 threshold on the isotonic-calibrated score scale**. The deployed app does not currently load that calibrated model. The raw and calibrated thresholds are not interchangeable.
- SHAP contributions are reported on the model's raw-margin scale. They are not percentage-point changes in churn probability and do not establish causation.
- Retention recommendations are rule-based decision-support suggestions; their causal effect on customer retention has not been established by this project.

## Limitations and Responsible Use

- **Single public dataset:** generalisation across banks, regions, and time periods has not been tested.
- **Reused holdout:** the holdout results are retrospective and should be confirmed on untouched data.
- **Uncalibrated score:** the displayed score is a model score and not a validated churn probability.
- **No outcome data:** customer value, campaign cost, offer acceptance, and retention outcomes are not part of the data, so financial benefit and causal effects cannot be estimated.
- **Sensitive attributes:** the model uses Age and Gender as inputs. Subgroup recall and false-positive rates differ across groups, which is a descriptive finding and not a complete fairness assessment.
- **Intended use:** this is a research prototype for decision support. It should not be used for consequential financial decisions or eligibility decisions without institutional review, fairness assessment, monitoring, and governance.

## Technology Stack

| Area | Technologies |
|:--|:--|
| Programming language | Python 3.12 |
| Web application | Streamlit |
| Machine learning | XGBoost, scikit-learn |
| Explainability | SHAP |
| Data processing | pandas, NumPy |
| Visualisation and model storage | Matplotlib, joblib |
| Testing | unittest |

## Repository Structure

```text
.
├── app.py                        # Streamlit application
├── recommendations.py            # Rule-based retention recommendation logic
├── requirements.txt              # Pinned dependencies
├── models/
│   ├── final_xgb_pipeline.joblib # Saved class-weighted XGBoost pipeline
│   └── decision_threshold.json   # Decision threshold (0.55)
├── notebooks/
│   ├── 01_data_audit.ipynb
│   └── 02_final_results_freeze.ipynb
├── results/
│   ├── evaluation tables and figures
│   └── verified_experiment_outputs/
├── scripts/
│   └── verify_project.py         # Project verification script
├── tests/
│   └── test_recommendations.py   # Unit tests for the recommendation logic
└── docs/
    └── images/
```

## Run Locally

Use Python 3.12. The dependency versions are pinned in `requirements.txt`.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Run the Checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\verify_project.py
```

- The unit tests cover the recommendation logic and do not need the dataset.
- `scripts/verify_project.py` checks the dataset, the stored decision threshold, and the loading and prediction of the saved model. It reads `Churn_Modelling.csv` from the repository root, so place a local copy there first (see [Dataset](#dataset)).
- Run both commands in the same version-compatible environment used for the application.

## Dataset

The inference application uses the saved model pipeline and its input schema. It does not load the raw training CSV and does not require a dataset upload from the user. The raw training CSV is not included in this repository. To reproduce the data-audit notebook, place a local copy named `Churn_Modelling.csv` in the repository root.

- **Source:** [Bank Customer Churn Modeling (Kaggle)](https://www.kaggle.com/datasets/barelydedicated/bank-customer-churn-modeling)
- **Size:** 10,000 records and 14 columns; target column `Exited` (2,037 churners, 20.37%).
- **Customer attributes used:** `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, and `EstimatedSalary`.

## Project Authors

- **Anmol Sharma** — [GitHub](https://github.com/anmolshr56)
- **Akanksha Singh** — [GitHub](https://github.com/akanksha572005singh-cloud)
