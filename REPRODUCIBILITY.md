# Reproducing the analysis

Run commands from the directory containing app.py. The application needs only requirements.txt. For every research command below, first run **python -m pip install -r research.txt** in the project environment. This also installs TensorFlow for ANN training. The actual runs used Python 3.12 on Linux x86-64 with XGBoost CPU 3.4.1 and TensorFlow CPU 2.21.0. The Windows configuration requests the corresponding standard packages.

## Data and partition

Use the [Bank Turnover Dataset](https://www.kaggle.com/datasets/barelydedicated/bank-customer-churn-modeling). Keep the original `Churn_Modelling.csv` file and its row order. The verification script checks the file against the SHA-256 digest below. Re-saving the CSV in a spreadsheet can change its contents.

SHA-256 of Churn_Modelling.csv

    3996cd1fa372e0db0cd9c0ebac35bbd4e8e3c65fb942bb010c826e7b1eeef0a0

The stratified split used seed 42. The 8,000 development rows contain 1,630 exits. Each outer validation fold includes 326 positives. Outer model seeds are 43 through 47 and the inner split seeds are 143 through 147. Scores in the calibration study are clipped to [0.00000001, 0.99999999] for fold metrics. The ten bins are left-closed, with the final bin including 1. The maximum pooled F1 rule breaks exact ties by precision and then by distance to 0.50.

## Commands and evidence

| Command | Result |
| --- | --- |
| python scripts/verify_project.py | Checks the model files and runs the tests. No source dataset is needed. |
| python audit.py | Recomputes the holdout counts, 5,000 paired bootstrap draws, rule coverage, sensitivity, mean absolute SHAP values and subgroup intervals. |
| python check_predictions.py | Replays the original 40 classifier folds and 15 calibration folds from the private local evidence directory. |
| python run_study.py | Checks the holdout and both display curves, trains all eight model settings, repeats calibration, runs nested threshold selection and checks the fresh predictions. |
| python check_calibration.py | Checks both packaged curves on the benchmark. In the local edition it also reconstructs the curves from the private out-of-fold scores and validates interpolation against scikit-learn. |
| python compare_models.py | Scores both fitted models on the same holdout. Checks the two official operating points, cross-applied cutoffs, sample profiles, subgroups and paired F1 interval. With the local evidence folder, also checks both score exports and both 11-point OOF grids. |
| python refit_fresh.py | Refits the full-development weighted model to results/fresh.ubj. The local edition checks each fresh score before saving. Platform differences can cause the check to fail. This command leaves both shipped fits unchanged. |
| python review_sheet.py --model fresh | Produces the equivalent private review sheet under results/fresh/ for the second model. |
| python review_sheet.py | Produces a private 2,000-row case audit and a blank sample of 20 cases per band. A second run refuses to overwrite a previous review template. |
| python make_figures.py | Rebuilds the five manuscript figures as PDF and PNG from the frozen aggregate tables and case C. |

Generated results go to results/. Run the full study in a fresh extraction if previous generated outputs need to be retained. It leaves both released model files and published tables unchanged. For a quick development check, scripts/validate_models_cv_export.py accepts --skip-ann. That output omits both neural network settings.

## Reading the reported tables

- reports/original preserves the supplied summaries. The field called PR_AUC in the original validation code came from average_precision_score. It is labeled Average_Precision here.
- reports/audit contains the recomputed quantities. For the eight-decimal isotonic scores, mean AUC and AP are 0.85854610 and 0.67743364. The supplied full-run summary reports 0.85866625 and 0.67754359. Ranking comparisons are sensitive to tied values. The original unrounded vectors are unavailable. The checker prints these discrepancies, tests the replay means and independently verifies non-ranking metrics.
- reports/rerun contains the Linux refits. The frozen run and refit agree on logistic regression and random forest to the reported precision. The XGBoost and ANN results vary. The weighted F1 maximum on pooled development scores occurred at 0.65 for Fresh and 0.55 for Original. Each of the five nested outer evaluations has its own independently selected inner cutoff. A training run leaves the two active model files and the application cutoffs unchanged.
- Table III uses fold means. Table IV uses the paired nested comparisons. Table V uses the replayed Original and Fresh calibration metrics and the pooled threshold search. Table VII pairs both models’ raw scores with the estimates in reports/audit/probability_examples.csv. Table VI and Table VIII use the previously examined holdout. Table VII uses synthetic software examples.
- The threshold experiment and rule audit measure classification and coverage. They contain no randomized campaign data, human ratings or revenue estimates. Treat the subgroup rates as descriptive. Human review, independent evaluation and a defined prediction horizon are needed before any operational use.

## Which model am I reviewing?

The UI keys `original` and `fresh` identify models/churn.ubj and models/fresh.ubj. Both take the same 13 encoded columns from the same 8,000 development rows. The original conversion preserved the fitted trees. The fresh fit used the same training design under Linux with two XGBoost threads. Original and Fresh are two separate fits on one benchmark. Each fit has its own development cutoff. Only the original cutoff is stored in the legacy transform.json. The MODELS entries in engine.py pair each fit with its own cutoff and reports.

The two holdout vectors contain scores for the same 2,000 records. The original export rounded to eight decimal places. The fresh export retained 17 significant digits. The local replay compares scores within the original rounding tolerance and checks the fresh scores exactly. model_comparison.csv includes the cross-applied cutoffs and 0.50 as a baseline. model_audit.json contains the decision overlap, primary prompts and 5,000 paired bootstrap draws summarized as percentile intervals. model_groups.csv gives the counts behind Fig. 5. model_examples.csv contains only synthetic profiles' outputs. All four files are in reports/audit.

An original score and its percentage are two formats of a single value. All decisions use unrounded scores. Both calibrated probabilities appear separately in the profile and PDF. The profile explanations use the selected booster’s raw margin.

## Calibrated probability display

Each fitted model has a separate isotonic regression curve in models/. The app checks a model digest to prevent attaching a curve to the wrong trees. The JSON stores aggregate raw-score intervals, row counts and exit counts. It contains no customer identifiers. Inference uses NumPy. The two raw boosters, shared transformations, model cutoffs, high-band rule and attribution logic are unchanged.

We chose isotonic regression because it had the smallest mean outer-fold Brier score for each run in the pre-existing development comparison. To fit the app curves, check_calibration.py uses only that run's 8,000 out-of-fold raw development scores and the matching exit labels. The development scores were produced in five folds. Each row was scored by a fit that excluded it. No holdout labels or holdout predictions enter the curve fit. The script checks row order, labels and disjoint partitions. It validates the fitted curves on the development scores, a dense grid and all holdout predictions.

The UI estimates are new fits to the pooled development scores. The calibration table in the study tab reports the earlier nested cross-validation experiment. The earlier research script also produced separate final calibrators using a different internal split. Those archived holdout probability columns are distinct from this app's estimates. Rebuilding the display curves exactly requires the original out-of-fold exports supplied with the Local edition. The GitHub edition can run without data and can verify the packaged models and curves against the benchmark if the CSV is present.

For a score inside a fitted group, the probability equals the group's number of exits divided by its record count. The app interpolates across gaps and clips to the nearest endpoint outside the fitted range. Small groups can produce extreme estimates. The benchmark does not establish how well these estimates transfer to another bank, population or period.

| Reused holdout, 2,000 rows | Raw Brier | Calibrated Brier | Raw ECE | Calibrated ECE |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.1306 | 0.1015 | 0.1361 | 0.0150 |
| Fresh | 0.1313 | 0.1018 | 0.1364 | 0.0179 |

Lower values indicate smaller errors. The Brier score averages squared errors. Expected calibration error (ECE) uses ten equal-width bins. These checks are retrospective. The raw review flags are unchanged for every holdout row. See reports/audit/probability_audit.csv and reports/audit/probability_examples.csv. The check script writes its own outputs under results/display_calibration/ and leaves the release files untouched.
