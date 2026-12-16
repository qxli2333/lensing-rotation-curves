from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "wlrotation-data"
OUTPUT = BASE / "wlrotation-output"


def output_dir():
    OUTPUT.mkdir(exist_ok=True)
    return OUTPUT
