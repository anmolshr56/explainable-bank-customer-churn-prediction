<div align="center">

# An Explainable Framework for Bank Customer Churn Prediction

### Calibration Analysis, Threshold Selection, and Retention Decision Support

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20Application-FF4B4B?logo=streamlit&logoColor=white)](https://explainable-bank-customer-churn-prediction.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.65.0-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-189FDD)](https://xgboost.readthedocs.io/)

**An explainable machine-learning framework for bank customer churn prediction and retention decision support.**

[Live Application](https://explainable-bank-customer-churn-prediction.streamlit.app/) · [GitHub Repository](https://github.com/anmolshr56/explainable-bank-customer-churn-prediction)

</div>

---

## Overview

This research project develops an explainable framework for estimating bank-customer churn risk, analysing the factors behind model outputs, and supporting retention decisions. It brings together a class-weighted XGBoost model, calibration experiments, decision-threshold analysis, SHAP explanations, and rule-based retention recommendations.

An interactive Streamlit application demonstrates the prediction and explanation workflow for an individual customer profile.

## Key Features

- **Churn prediction:** class-weighted XGBoost pipeline for customer-level churn-risk scoring.
- **Calibration analysis:** comparison of raw model scores with sigmoid and isotonic calibration experiments.
- **Threshold selection:** analysis of decision cutoffs on their corresponding score scales.
- **Explainability:** SHAP contributions to help interpret the features influencing an individual model output.
- **Retention decision support:** transparent, rule-based recommendations linked to selected positive SHAP drivers.
- **Interactive application:** Streamlit interface for customer inputs, prediction results, explanations, and recommendations.

## Live Application

**[Launch the Explainable Bank Customer Churn Prediction App](https://explainable-bank-customer-churn-prediction.streamlit.app/)**

The deployed application loads the saved model pipeline included in this repository. Users do not need to upload or provide a training dataset to use the application.

## Research Results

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

## Model and Interpretation Notes

- The **deployed application** uses the saved raw class-weighted XGBoost pipeline and a **0.55 decision threshold**. Its displayed score is labelled uncalibrated.
- The research artefacts separately record calibration experiments. Isotonic calibration was selected in the recorded cross-validation analysis, with a **0.30 threshold on the isotonic-calibrated score scale**. The deployed app does not currently load that calibrated model. The raw and calibrated thresholds are not interchangeable.
- SHAP contributions are reported on the model's raw-margin scale. They are not percentage-point changes in churn probability and do not establish causation.
- Retention recommendations are rule-based decision-support suggestions; their causal effect on customer retention has not been established by this project.

## Application Preview

<div align="center">

![Customer profile and prediction summary](docs/images/prediction-report-page-1.png)

*Customer profile and prediction summary*

![SHAP explanation and retention recommendations](docs/images/shap-waterfall-and-recommendations.png)

*SHAP explanation and retention decision support*

</div>

## Technology Stack

| Area | Technologies |
|:--|:--|
| Programming language | Python 3.12 |
| Web application | Streamlit |
| Machine learning | XGBoost, scikit-learn |
| Explainability | SHAP |
| Data processing | pandas, NumPy |
| Visualisation and model storage | Matplotlib, joblib |

## Repository Structure

```text
.
├── app.py
├── recommendations.py
├── requirements.txt
├── models/
│   ├── final_xgb_pipeline.joblib
│   └── decision_threshold.json
├── notebooks/
│   ├── 01_data_audit.ipynb
│   └── 02_final_results_freeze.ipynb
├── results/
│   ├── evaluation tables and figures
│   └── verified_experiment_outputs/
├── scripts/
│   └── verify_project.py
├── tests/
│   └── test_recommendations.py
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

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

### Run the Checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\verify_project.py
```

## Dataset

The inference application uses the saved model pipeline and its input schema. It does not load the raw training CSV and does not require a dataset upload from the user. The raw training CSV is not included in this repository. To reproduce the data-audit notebook, place a local copy named `Churn_Modelling.csv` in the repository root.

## Project Authors

- **Anmol Sharma** — [GitHub](https://github.com/anmolshr56)
- **Akansha Singh** — [GitHub](https://github.com/akanksha572005singh-cloud)
