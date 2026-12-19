import os
from pathlib import Path

log_handle = Path("out.log")
population_handle = Path("populations.csv")


BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_WORK_ROOT = Path(os.environ.get("GA_WORK_ROOT", BASE_DIR / "workspace")).resolve()
DEFAULT_REFERENCE_DIR = (DEFAULT_WORK_ROOT / "reference").resolve()

BLOCKS = [16, 11, 8, 6, 4, 3]  # Si
