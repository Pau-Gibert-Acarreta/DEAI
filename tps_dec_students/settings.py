import os 
#One class will get dropped due to having just 1 row in the dataset
SAMPLE_FRACTION = float(os.environ.get("TPS_DEC_SAMPLE_FRACTION", "0.05"))
SAMPLE_SEED = int(os.environ.get("TPS_DEC_SAMPLE_SEED", "42"))
MIN_CLASS_ROWS = 5 

if not 0 < SAMPLE_FRACTION <=1:
    raise ValueError("SAMPLE_FRACTION must greater than 0 and at most 1 ")

def sample_rows(df):
    if SAMPLE_FRACTION < 1:
       df = df.sample(frac=SAMPLE_FRACTION, random_state=SAMPLE_SEED).reset_index(drop=True)
    counts = df["Cover_Type"].value_counts()
    keep = counts[counts >= MIN_CLASS_ROWS].index
    return df[df["Cover_Type"].isin(keep)]

