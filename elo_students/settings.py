import os
from pathlib import Path

SAMPLE_FRACTION = float(os.environ.get("ELO_SAMPLE_FRACTION", "0.2"))
SAMPLE_SEED = int(os.environ.get("ELO_SAMPLE_SEED", "42"))
DATA_ROOT = Path(os.environ.get("ELO_DATA_ROOT", "./input/lake/full"))

if not 0 < SAMPLE_FRACTION <= 1:
    raise ValueError("SAMPLE_FRACTION must be greater than zero and at most one")