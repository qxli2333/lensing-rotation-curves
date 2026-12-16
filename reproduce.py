"""Recompute rotation curves, fits and shear tests, then render the five JCAP figures."""
from pathlib import Path
import subprocess
import sys

STEPS = (
    "deprojection.py",
    "injection_slope.py",
    "halo_models.py",
    "shear_systematics.py",
    "random_null.py",
    "slope_comparison.py",
    "plot_rotation.py",
    "plot_environment.py",
    "plot_slopes.py",
    "plot_null_tests.py",
)

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for step in STEPS:
        subprocess.run([sys.executable, str(root / step)], check=True)
