# Project changes

## GitHub release · 31 December 2026

- Updated the publishing instructions for the existing repository. Added ignore rules for local credentials, correspondence and individual review exports.
- Kept the application, model files, calibration curves, decision cutoffs and published results unchanged.

## Conference release · 30 December 2026

- Checked both models against the manuscript. Added tests for the six operating points, the six profile outputs and PDF generation with either model selected.
- Included the display calibration audit in run_study.py. It runs before retraining. The release scripts leave both saved boosters and both fitted calibration curves unchanged.
- Moved the check for an existing reviewer template ahead of the case export. A repeated run with the template still present now leaves both files intact.
- Preserved the interface, raw values, percentages, calibrated probabilities, thresholds and review prompts from the calibrated edition. No additional app packages are needed.

## Calibrated probability display

- Added side-by-side probability estimates for both models. The selected model still determines the raw review score, band, suggestions and TreeSHAP contributions.
- Added calibration group counts, interpolation and range handling, plus a model identity check. The standard app still uses the same dependencies.
- Added probability estimates to profile PDFs and private review sheets. Added separate audit tables and regression tests for calibration.

## Two-model edition

- Added a second trained XGBoost booster at 0.65. The original 0.55 fit remains the default. The selector updates the decision, score, band, explanations, rule prompts, study plots and downloaded PDF without clearing profile inputs.
- Kept decimal values and added a separate score percentage in the app and PDF. Preserved the high-band boundary and the four feature rules.
- Added both-model checks against stored predictions, paired uncertainty, threshold comparisons, subgroup counts and example scores. Added a fresh training script that writes only to results/.
- Included regression tests for switching, preserving inputs and reproducing the fresh examples.

## What remains fixed for Original

The weighted XGBoost trees, training statistics, category order, 0.55 review cutoff, 0.75 display boundary and four feature rules follow the Step 8 application. The fitted trees came from the original model, with no refitting during conversion. The exported native booster and compact preprocessing settings reproduce the original holdout scores to within 0.00000001. The original decision path continues to use its raw score.

## What changed

- Replaced the dependency on an executable Python pickle with the XGBoost native model and explicit transformation settings. The app verifies the feature count, tree count and attribution sum. The verification script checks the release-file digests.
- Used XGBoost's exact native tree contributions. The display preserves raw account values, reports the baseline and margin and distinguishes score changes from intervention effects.
- Added example switching, immediate recalculation, a threshold explorer and a downloadable one-page PDF. All 13 encoded inputs appear in the expanded table and the report. Inputs outside the benchmark ranges are rejected.
- Preserved the Step 6 rule order, positive-share test, top-three test, fallback behavior and zero-balance safeguard. Added input validation and a sensitivity analysis. The review prompts leave intervention choices to the reviewer.
- Replaced the notebook's manually entered headline figures with scripts that read predictions or score the actual records. Separated average precision from trapezoidal PR area, pooled scores from fold means, and saved-model evidence from retraining.
- Added nested threshold selection with and without class weighting, matched-capacity lists, Wilson intervals, a paired interval for the F1 difference, and a new geographic breakdown. New exports preserve 17 significant digits.
- Added cross-platform test configuration in the publishing package. The local package includes a Windows launcher, row-level evidence for verification and the benchmark CSV.

## Data handling

The GitHub release excludes personal correspondence, academic forms, individual customer records, legacy models, notebook outputs and local environments. See [project credits](ACKNOWLEDGMENTS.md) for attribution.
