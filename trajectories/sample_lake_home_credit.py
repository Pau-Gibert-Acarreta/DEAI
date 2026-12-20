import shutil
import sys
from pathlib import Path
import pandas as pd

SEED = 42
BY_APPLICANT = [
    "bureau",
    "previous_application",
    "POS_CASH_balance",
    "installments_payments",
    "credit_card_balance",
]

def read(lake,table):
    return pd.read_parquet(lake/"full"/table)

def write(out_lake, table, df):
    out_dir = out_lake / "full" / table
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "part-0.parquet", index=False)
    print(f"{table}: {len(df)} rows", flush=True)
    
def main():
    source_input = Path(sys.argv[1]).resolve() / "input"
    frac = float(sys.argv[2])
    out_input = Path(sys.argv[3]).expanduser().resolve()
    lake, out_lake = source_input/"lake", out_input/"lake"
    
    applications = read(lake, "application_train")
    applications_sampled = applications.sample(frac=frac, random_state=SEED)
    write(out_lake, "application_train",applications_sampled)
    applicant_ids = set(applications_sampled["SK_ID_CURR"])
    
    for table in BY_APPLICANT:
        df = read(lake, table)
        df = df[df["SK_ID_CURR"].isin(applicant_ids)]
        write(out_lake, table, df)
        if table == "bureau":
            bureau_ids = set(df["SK_ID_BUREAU"])
    
    balance = read(lake, "bureau_balance")
    write(out_lake, "bureau_balance", balance[balance["SK_ID_BUREAU"].isin(bureau_ids)])
    shutil.copy(lake/ "DATA_DICTIONARY.md", out_lake / "DATA_DICTIONARY.md")
    
if __name__ == "__main__":
    main()
    