<div align="center">

# An Explainable Framework for Bank Customer Churn Prediction

### Calibration Analysis, Threshold Selection, and Retention Decision Support

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20Application-FF4B4B?logo=streamlit&logoColor=white)](https://explainable-bank-customer-churn-prediction.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.65.0-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-189FDD)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-6C3FC5)](https://shap.readthedocs.io/)
[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-23%20passing-2EA44F)](tests/)

**Compare two XGBoost models on the same profile, inspect their churn estimates and see why a case was flagged for review.**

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

On the same 2,000 historical records, **Original** flagged 489 customers and detected 278 exits. **Fresh** flagged 365 and detected 243. Original identified 35 more exits at the cost of 124 extra reviews and 89 more false alarms.

The Streamlit application compares two class-weighted XGBoost models trained on the same 8,000 development records. **Original** comes from the first training run. **Fresh** comes from a second run with the same settings. Each has its own decision threshold and calibration curve. The selected model controls the review flag, explanation and suggested follow-up.

### At a Glance

| | |
|:--|:--|
| **Problem** | Binary churn prediction for bank customers (20.37% recorded exits) |
| **Data** | Bank Turnover Dataset, 10,000 records, 14 columns and ten customer attributes |
| **Models compared** | Logistic Regression, Random Forest, XGBoost and an Artificial Neural Network, each with and without class weighting |
| **Selected model** | Class-weighted XGBoost, with two saved fits for comparison |
| **Decision threshold** | Original **0.55** (default) and Fresh **0.65** on the raw score |
| **Calibration** | Separate isotonic probability estimates for both fits, displayed side by side |
| **Explainability** | Exact TreeSHAP contributions for each profile and global feature importance |
| **Decision support** | Review suggestions based on profile conditions and positive contributions |
| **Interface** | Streamlit with three fictional profiles, study results and a downloadable PDF review |

### Research Questions

1. How does class weighting affect precision and recall across four model families?
2. Does weighting still improve F1 when weighted and unweighted XGBoost can each select a threshold?
3. How closely do raw, sigmoid-calibrated and isotonic-calibrated scores match observed exit rates?
4. How often do the main positive TreeSHAP contributions support a specific review suggestion?

## Key Features

- **Churn prediction** — Switch between Original and Fresh without re-entering the profile.
- **Model comparison** — Compare eight training settings across the same five stratified folds.
- **Calibration analysis** — View each model’s estimated probability alongside the selected raw score and its percentage.
- **Threshold selection** — Explore 11 cutoffs in the study tab without changing the active review threshold.
- **Explainability** — Inspect the contribution of each of the 13 encoded inputs to the selected model’s raw margin.
- **Retention decision support** — See which account conditions and model contributions triggered a suggestion.
- **Interactive application** — Export a PDF with the selected decision, both estimates, the explanation and the review prompts.
- **Verifiable design** — Check model files and run 23 automated tests without downloading the dataset.

## Live Application

**[Launch the Explainable Bank Customer Churn Prediction App](https://explainable-bank-customer-churn-prediction.streamlit.app/)**

Use fictional profiles only. No dataset upload is needed. An idle Streamlit app may take a moment to start. If the hosted demo shows only one model, [run this release locally](#run-locally) to compare both fits.

### How to Use the Application

1. Open **Profile review**. Start with **Case B**, select another example or edit the ten customer attributes.
2. Under **Choose a fitted model**, switch between **Original · 0.55** and **Fresh · 0.65**. Check the raw score against the selected cutoff.
3. Compare the two estimates under **Calibrated churn probability**. Expand **Why are the percentages different?** for details.
4. Read the prompt under **Suggested review** and inspect the chart under **What moved the score?** Choose **Download profile review (PDF)** to save the result.
5. Open **Study results** to explore the holdout counts, threshold grid and calibration metrics.

| Example | Original raw score | Original calibrated estimate | Fresh raw score | Fresh calibrated estimate |
|:--|--:|--:|--:|--:|
| Case A | 0.3877 (38.77%) | 16.31% | 0.3542 (35.42%) | 16.94% |
| Case B | 0.6038 (60.38%) | 31.71% | 0.5940 (59.40%) | 30.46% |
| Case C | 0.9762 (97.62%) | 94.40% | 0.9609 (96.09%) | 87.34% |

In **Case B**, 0.6038 and 60.38% express the same raw score. Original flags the case because 0.6038 exceeds 0.55. Its calibrated estimate is **31.71%**, based on 65 exits among 205 development records with similar scores. Fresh scores the same profile at 0.5940, below 0.65, and estimates **30.46%** from 46 exits among 151 records.

### Risk Bands

| Band | Original raw score | Fresh raw score | Note |
|:--|:--|:--|:--|
| Below threshold | Below 0.55 | Below 0.65 | Routine monitoring |
| Medium | 0.55 to below 0.75 | 0.65 to below 0.75 | Flagged for review |
| High | 0.75 or above | 0.75 or above | Flagged for review |

The app compares the unrounded raw score with the selected cutoff. Both models use 0.75 as a display boundary and for the priority fallback rule. The study did not optimise that boundary.

## Research Workflow

```mermaid
flowchart TD
    A["10,000 bank records"] --> B["Stratified split"]
    B --> C["8,000 development records"]
    B --> D["2,000 holdout records"]
    C --> E["Five-fold comparison of four model families"]
    E --> F["Weighted XGBoost · Original and Fresh"]
    F --> G["Raw score cutoffs · 0.55 and 0.65"]
    F --> H["Separate isotonic probability estimates"]
    F --> I["TreeSHAP contributions"]
    G --> J["Review flags and suggestions"]
    I --> J
    J --> K["Streamlit profile review and PDF"]
    H --> K
    D --> L["Retrospective comparison of both fits"]
    G --> L
    H --> L
```

## Research Results

### Dataset and Evaluation Protocol

- **Data** — The dataset contains 2,037 exits among 10,000 customers. No records were duplicated and no values were missing. Excluding `RowNumber`, `CustomerId`, `Surname` and the target `Exited` leaves ten attributes.
- **Split** — A stratified 80/20 split with seed 42 assigned 8,000 records to development and 2,000 to the holdout. The holdout contains 407 exits.
- **Preprocessing** — Each training partition supplied the scaling parameters for eight numerical and binary inputs. One-hot encoding of `Geography` and `Gender` added five indicators.
- **Validation** — Each of the five outer folds used 6,400 training records and 1,600 evaluation records. Separate inner folds supported calibration and threshold selection.
- **Metrics** — Accuracy, precision, recall, F1-score, ROC-AUC and average precision (AP). AP summarises precision across changes in recall.

### Model Comparison

Mean scores from the [original five-fold comparison](reports/original/cv_summary_results.csv) at a raw decision threshold of 0.50.

| Model | Class weighting | Accuracy | Precision | Recall | F1-score | ROC-AUC | AP |
|:--|:--:|--:|--:|--:|--:|--:|--:|
| Logistic Regression | No | 0.810 | 0.597 | 0.214 | 0.315 | 0.763 | 0.469 |
| Random Forest | No | 0.858 | 0.747 | 0.455 | 0.565 | 0.850 | 0.668 |
| XGBoost | No | 0.862 | 0.749 | 0.486 | 0.589 | 0.863 | 0.698 |
| Neural Network | No | 0.858 | 0.739 | 0.466 | 0.571 | 0.854 | 0.682 |
| Logistic Regression | Yes | 0.708 | 0.380 | 0.686 | 0.489 | 0.766 | 0.457 |
| Random Forest | Yes | 0.841 | 0.612 | 0.596 | 0.603 | 0.849 | 0.652 |
| **XGBoost** | **Yes** | 0.819 | 0.543 | 0.702 | **0.612** | 0.860 | 0.692 |
| Neural Network | Yes | 0.786 | 0.483 | 0.745 | 0.586 | 0.852 | 0.676 |

- Class weighting increased recall and reduced precision for all four classifiers.
- Weighted XGBoost had the highest mean F1 at 0.50 (0.6117). Unweighted XGBoost had the highest average precision (0.6978).
- In the [nested threshold experiment](reports/rerun/nested_thresholds.csv), each model selected its own cutoff within the training folds. Mean F1 was 0.6196 without class weighting and 0.6147 with weighting.

### Decision Threshold

For each run, every development record received a score from a model trained without that record. We tested cutoffs from 0.20 to 0.70 in steps of 0.05 and chose the one that maximised F1 across all 8,000 out-of-fold scores.

| Fit | F1 at 0.50 | F1 at 0.55 | F1 at 0.65 | Selected cutoff |
|:--|--:|--:|--:|--:|
| Original | 0.6121 | **0.6192** | 0.6189 | **0.55** |
| Fresh | 0.6094 | 0.6130 | **0.6194** | **0.65** |

The [Original](reports/audit/original_grid.csv) and [Fresh](reports/rerun/fresh_grid.csv) grids pool counts before calculating F1. The model comparison above averages the five individual F1 scores. These two calculations can give slightly different values.

### Holdout Performance

The table compares both models at the cutoffs selected on development data. Of the 2,000 customers in the holdout, 407 exited and 1,593 stayed.

| Metric | Original at 0.55 | Fresh at 0.65 |
|:--|--:|--:|
| Accuracy | 0.8300 | 0.8570 |
| Precision | 0.5685 | 0.6658 |
| Recall | 0.6830 | 0.5971 |
| F1-score | 0.6205 | 0.6295 |
| ROC-AUC | 0.8611 | 0.8582 |
| Average precision | 0.7068 | 0.7071 |
| Customers flagged | 489 (24.45%) | 365 (18.25%) |
| True positives | 278 | 243 |
| False positives | 211 | 122 |
| False negatives | 129 | 164 |
| True negatives | 1,382 | 1,471 |

Applying the [same three cutoffs to both fits](reports/audit/model_comparison.csv) separates the effect of changing the threshold from the effect of refitting.

| Fit | Cutoff | Accuracy | Precision | Recall | F1-score | Flagged |
|:--|--:|--:|--:|--:|--:|--:|
| Original | 0.50 | 0.8130 | 0.5302 | 0.7125 | 0.6080 | 547 |
| Original | 0.55 | 0.8300 | 0.5685 | 0.6830 | 0.6205 | 489 |
| Original | 0.65 | 0.8535 | 0.6508 | 0.6044 | 0.6268 | 378 |
| Fresh | 0.50 | 0.8095 | 0.5234 | 0.7150 | 0.6044 | 556 |
| Fresh | 0.55 | 0.8275 | 0.5628 | 0.6830 | 0.6171 | 494 |
| Fresh | 0.65 | 0.8570 | 0.6658 | 0.5971 | 0.6295 | 365 |

When we raised the cutoff from 0.55 to 0.65 on Original, the model flagged 111 fewer customers and detected 32 fewer exits. At the same 0.65 cutoff, Fresh flagged 13 fewer customers and detected three fewer exits than Original.

At their selected cutoffs, Fresh exceeded Original by 0.0090 in F1. The [paired 95% bootstrap interval](reports/audit/model_audit.json) from 5,000 resamples ranged from −0.0153 to 0.0320. It includes zero, so the comparison does not establish a clear F1 advantage.

> **Note** — Earlier model comparisons used this holdout. These results are retrospective. An independent evaluation would require new data.

### Calibration Experiment

We compared raw scores with sigmoid and isotonic calibration across five outer folds for each weighted model. The table reports fold means. The last column gives the cutoff that maximised pooled out-of-fold F1 on each score scale.

| Fit | Score variant | Brier score | Log loss | ECE | ROC-AUC | AP | Best cutoff |
|:--|:--|--:|--:|--:|--:|--:|--:|
| Original | Raw | 0.1281 | 0.4038 | 0.1238 | 0.8597 | 0.6923 | 0.55 |
| Original | Sigmoid | 0.1057 | 0.3480 | 0.0289 | 0.8597 | 0.6923 | 0.35 |
| Original | Isotonic | 0.1041 | 0.3481 | 0.0159 | 0.8585 | 0.6774 | 0.30 |
| Fresh | Raw | 0.1282 | 0.4040 | 0.1243 | 0.8603 | 0.6928 | 0.65 |
| Fresh | Sigmoid | 0.1056 | 0.3473 | 0.0290 | 0.8603 | 0.6928 | 0.40 |
| Fresh | Isotonic | 0.1039 | 0.3455 | 0.0179 | 0.8597 | 0.6749 | 0.35 |

Isotonic calibration gave the lowest mean Brier score and expected calibration error (ECE) for both fits. The Brier score measures mean squared error against the exit label. ECE measures the gap between mean scores and observed exit rates across ten equal-width bins, weighted by bin size.

For the application, we fitted a separate isotonic curve to each model’s 8,000 out-of-fold development scores and labels. The curves use no holdout labels. The [display calibration audit](reports/audit/probability_audit.csv) checks these curves on the reused holdout.

| Fit | Raw Brier score | Calibrated Brier score | Raw ECE | Calibrated ECE |
|:--|--:|--:|--:|--:|
| Original | 0.1306 | 0.1015 | 0.1361 | 0.0150 |
| Fresh | 0.1313 | 0.1018 | 0.1364 | 0.0179 |

The calibrated estimates leave every review flag unchanged. The app always uses the selected raw cutoff.

### Explainability

The [global importance table](reports/audit/importance.csv) ranks inputs by their mean absolute TreeSHAP contribution to **Original** across the 2,000 holdout records. Values are in raw-margin units.

| Rank | Feature | Mean \|SHAP\| |
|:--:|:--|--:|
| 1 | Age | 0.9158 |
| 2 | NumOfProducts | 0.8265 |
| 3 | IsActiveMember | 0.4310 |
| 4 | Balance | 0.3002 |
| 5 | Gender = Female | 0.2411 |
| 6 | Geography = Germany | 0.1977 |

### Retention Recommendation Layer

For a flagged profile, the app ranks all positive TreeSHAP contributions. A feature must rank in the top three, account for at least 10% of the total positive contribution and meet the corresponding condition below. The app returns up to three suggestions in descending order of contribution.

| Condition | Suggestion |
|:--|:--|
| Score below the selected cutoff | Routine engagement monitoring |
| `IsActiveMember` = 0 (eligible) | Engagement outreach |
| `NumOfProducts` ≥ 3 (eligible) | Product portfolio review |
| `Balance` > 0 (eligible) | Relationship-focused service |
| `Tenure` ≤ 2 (eligible) | Early relationship support |
| Flagged, no eligible rule, score ≥ 0.75 | Priority retention review |
| Flagged, no eligible rule, score below 0.75 | Targeted retention review |

The [rule audit](reports/audit/model_audit.json) found a feature-specific suggestion for 355 of 489 Original flags (72.6%) and 279 of 365 Fresh flags (76.4%). The remaining 134 and 86 flags received fallback suggestions. These figures measure how often the rules apply. The dataset provides no evidence that a suggestion prevents churn.

## Model and Interpretation Notes

- **Raw score** — The percentage beside the score is the same value multiplied by 100. The review decision uses the unrounded score.
- **Calibrated probability** — Each estimate reflects the observed exit rate among development records with similar scores. The app interpolates between groups and uses the nearest endpoint outside the fitted range.
- **TreeSHAP** — Contributions add to the baseline on the model’s raw log-odds scale. They explain how the model scored a profile and do not measure percentage-point changes in churn probability.
- **Review suggestions** — The 0.75 band boundary, top-three limit and 10% contribution rule are design choices. No intervention trial has validated them.

## Limitations and Responsible Use

- **Single public dataset** — The study has no independent bank or later cohort for validation.
- **Reused holdout** — Prior comparisons used the same 2,000 records. The confidence intervals condition on the fitted models and cutoffs.
- **Prediction period** — The dataset specifies no common forecast horizon. A historical group rate cannot guarantee an individual outcome.
- **Intervention outcomes** — The data contain no campaign costs, offer acceptance or retention outcomes. They cannot establish the financial benefit of contacting a customer.
- **Sensitive attributes** — Age and gender enter the models. [Subgroup recall and false-positive rates](reports/audit/model_groups.csv) vary across groups. The comparisons alone cannot establish fairness.
- **Intended use** — Use fictional profiles for research and demonstration. Do not enter real customer details or use the app for credit, pricing, eligibility or automated outreach.

## Technology Stack

| Area | Technologies |
|:--|:--|
| Programming language | 64-bit Python 3.12 |
| Web application | Streamlit 1.65.0 |
| Machine learning | XGBoost 3.4.1 for inference, with scikit-learn and TensorFlow/Keras for research |
| Explainability | Exact TreeSHAP through XGBoost |
| Data processing | pandas, NumPy, SciPy |
| Visualisation and model storage | Matplotlib, XGBoost UBJ models and JSON settings |
| Testing | Python `unittest`, Streamlit AppTest and GitHub Actions |

## Repository Structure

```text
.
├── app.py                         # Streamlit application
├── engine.py                      # Encoding, model selection and TreeSHAP
├── calibration.py                 # Calibrated estimates and group counts
├── recommendations.py             # Review bands and suggestions
├── visuals.py                     # Contribution plots and PDF reviews
├── requirements.txt               # Application and test dependencies
├── research.txt                   # Additional research dependencies
├── models/
│   ├── churn.ubj                  # Original weighted XGBoost
│   ├── fresh.ubj                  # Fresh weighted XGBoost
│   ├── churn.isotonic.json        # Original calibration curve
│   ├── fresh.isotonic.json        # Fresh calibration curve
│   ├── transform.json             # Input schema and preprocessing settings
│   └── SHA256SUMS                 # Model and settings checksums
├── reports/
│   ├── original/                  # Original experiment summaries
│   ├── rerun/                     # Replication and nested threshold results
│   └── audit/                     # Holdout, probability and rule comparisons
├── scripts/
│   ├── verify_project.py          # Check model files and run all tests
│   ├── validate_models_cv_export.py
│   ├── validate_calibration.py
│   └── nested_thresholds.py
├── tests/                         # Application, engine, rules and release tests
├── .github/workflows/test.yml     # Ubuntu and Windows test workflow
├── .streamlit/config.toml         # Application theme
├── audit.py                       # Holdout and subgroup checks
├── compare_models.py              # Matched comparisons at three cutoffs
├── check_calibration.py           # Display probability checks
├── check_predictions.py           # Prediction export checks
├── refit_fresh.py                 # Refit to a separate output file
├── review_sheet.py                # Private review templates
├── run_study.py                   # Full research workflow
├── make_figures.py                # Manuscript figures
├── REPRODUCIBILITY.md             # Data, methods and output guide
├── CHANGELOG.md                   # Implementation changes
├── ACKNOWLEDGMENTS.md             # Project and source credits
└── PUBLISHING.md                  # Publishing and deployment notes
```

## Run Locally

Use **64-bit Python 3.12**. Open a terminal in the repository root, where `app.py` and `requirements.txt` are located. The app and tests run without the training CSV, TensorFlow or a separate SHAP installation.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --browser.serverAddress=localhost
```

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address=127.0.0.1 --browser.serverAddress=localhost
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Run the Checks

Run the verification script from the repository root. It checks the SHA-256 digests in `models/SHA256SUMS` and runs the complete test suite.

```powershell
.\.venv\Scripts\python.exe scripts\verify_project.py
```

On macOS or Linux, use the activated environment.

```bash
python scripts/verify_project.py
```

The 23 tests cover model switching, input validation, calibrated estimates, recommendation rules, all six combinations of model and cutoff, the three example profiles and PDF generation. The [GitHub Actions workflow](.github/workflows/test.yml) runs these checks on Ubuntu and Windows.

To reproduce the research, download the [dataset](#dataset) first. Run the following commands with the virtual environment active. In PowerShell, you can replace `python` with `.\.venv\Scripts\python.exe`.

```bash
python -m pip install -r research.txt
python run_study.py
python make_figures.py
```

For a shorter check with the dataset, run `python compare_models.py` and `python check_calibration.py`. These commands evaluate the saved models and curves without retraining. See the [reproducibility guide](REPRODUCIBILITY.md) for the full procedure, the [change log](CHANGELOG.md) for implementation details and the [credits](ACKNOWLEDGMENTS.md) for attribution.

## Dataset

The repository contains both fitted models, three fictional examples and aggregate results. For research runs, place the original `Churn_Modelling.csv` beside `app.py`. Keep its row order and file contents unchanged. The research scripts write to `results/` and leave the shipped models intact.

- **Source** — [Bank Turnover Dataset (Kaggle)](https://www.kaggle.com/datasets/barelydedicated/bank-customer-churn-modeling)
- **Size** — 10,000 records and 14 columns. The target `Exited` records 2,037 exits (20.37%).
- **Customer attributes used** — `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember` and `EstimatedSalary`.

The public repository excludes the training CSV and individual prediction exports. A fresh run uses the public dataset. Reconstructing the exact saved calibration curves also requires the archived out-of-fold scores in the private local edition.

## Project Authors

We developed this project together at Galgotias University. Our work combines model evaluation, probability calibration and individual customer explanations in a Streamlit application.

- **Anmol Sharma** — [GitHub](https://github.com/anmolshr56)
- **Akanksha Singh** — [GitHub](https://github.com/akanksha572005singh-cloud)
