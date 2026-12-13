"""Run the seven project notebooks in order, saving their outputs in place.

Same as the loop in the README's "How to run" section. Part 2 must run
before Parts 3 to 7, and Part 5 before Part 6, so the order matters.

Usage:
    python run_all.py
"""

import subprocess
import sys
from pathlib import Path

NOTEBOOKS = [
    "01_EDA",
    "02_Preprocessing",
    "03_Association_Mining",
    "04_Classification",
    "05_Clustering",
    "06_Outlier_Detection",
    "07_Time_Series",
]

ROOT = Path(__file__).resolve().parent


def main() -> None:
    for nb in NOTEBOOKS:
        path = ROOT / "notebooks" / f"{nb}.ipynb"
        print(f"Running {path.relative_to(ROOT)}", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "jupyter", "nbconvert",
                "--to", "notebook", "--execute", "--inplace",
                "--ExecutePreprocessor.timeout=1500",
                str(path),
            ],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
