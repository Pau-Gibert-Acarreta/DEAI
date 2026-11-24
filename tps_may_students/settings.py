"""Shared settings for every TPS pipeline"""

import os

SAMPLE_FRACTION = float(os.environ.get("TPS_SAMPLE_FRACTION", "0.3"))
SAMPLE_SEED = int(os.environ.get("TPS_SAMPLE_SEED", "42"))

if not 0 < SAMPLE_FRACTION <= 1:
    raise ValueError("SAMPLE_FRACTION must be greater than zero and at most one")


def sample_rows(df):
    """Seeded row sample of the training table; a fraction of 1.0 keeps all rows in file order."""
    if SAMPLE_FRACTION >= 1:
        return df
    return df.sample(frac=SAMPLE_FRACTION, random_state=SAMPLE_SEED).reset_index(drop=True)