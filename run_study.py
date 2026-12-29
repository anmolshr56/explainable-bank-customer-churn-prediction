"""Recompute all development experiments without replacing either fitted model."""

import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
if __name__ == "__main__":
    for key, value in [
        ("TF_NUM_INTRAOP_THREADS", "2"),
        ("TF_NUM_INTEROP_THREADS", "1"),
        ("OPENBLAS_NUM_THREADS", "1"),
        ("OMP_NUM_THREADS", "2"),
    ]:
        os.environ.setdefault(key, value)
    for command in [
        ("audit.py",),
        ("compare_models.py",),
        ("check_calibration.py",),
        ("scripts/validate_models_cv_export.py",),
        ("scripts/validate_calibration.py",),
        ("scripts/nested_thresholds.py",),
        ("check_predictions.py", "--fresh"),
    ]:
        print("Running", *command, flush=True)
        subprocess.run([sys.executable, "-u", *command], cwd=root, check=True)
