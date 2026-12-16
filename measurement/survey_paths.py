"""Locations of survey inputs and intermediate measurement products."""
import os
from pathlib import Path

WORK = Path(os.environ.get("WLROT_WORK", ".")).expanduser().resolve()
INPUTS = Path(os.environ.get("WLROT_INPUTS", WORK / "inputs")).expanduser().resolve()
