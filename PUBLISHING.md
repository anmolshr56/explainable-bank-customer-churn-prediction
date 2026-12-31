# Publishing the churn app

## Check the release

Use Python 3.12 and the [setup instructions](README.md#run-locally). From the directory containing `app.py`, run

```shell
python scripts/verify_project.py
```

This command verifies the model files and runs the tests without the training CSV. For a manual check, open Cases A, B and C. Switch between Original (0.55) and Fresh (0.65) for each case. Confirm that the profile inputs stay fixed and that the PDF follows the selected model.

## Update the existing repository

Work from an up-to-date clone of the repository. Keep the existing Git history. Place `app.py`, the other Python modules and the project documents at the repository root. Include `.streamlit/`, `.github/`, `models/`, `reports/`, `scripts/` and `tests/`. The app needs both boosters, their isotonic calibration files and the shared transformation settings.

Stage only the intended changes. Inspect the list and diff before committing.

```shell
git status --short
git diff --cached --stat
git diff --cached
```

Publish a regular commit to the existing branch. If someone else has pushed changes, review them first. Check [the test workflow](.github/workflows/test.yml) on GitHub after the push.

Keep credentials, correspondence, virtual environments, ZIP files, the training CSV and individual predictions or review sheets out of the repository. The public reports contain aggregate results and fictional examples. See [project credits](ACKNOWLEDGMENTS.md) for source information and [reproducibility](REPRODUCIBILITY.md) for the inputs needed for the research runs.

## Deploy on Streamlit

Select the repository's `main` branch, `app.py` at the root and Python 3.12. Install the dependencies from `requirements.txt`. The app loads the fitted models locally and needs no API keys or dataset upload. Use fictional profiles on a public deployment.
