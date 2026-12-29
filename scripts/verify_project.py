"""Check that the installed release can reproduce example scores without a CSV."""

import hashlib
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    for line in (root / "models/SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        if hashlib.sha256((root / "models" / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Model file does not match the release manifest: {name}")
    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=root, check=True
    )
