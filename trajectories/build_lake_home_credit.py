import sys
from pathlib import Path
import pandas as pd

#Building parquet files for the "home_credit_student" trajectory
TABLES = ["application_train",
    "bureau",
    "bureau_balance",
    "previous_application",
    "POS_CASH_balance",
    "installments_payments",
    "credit_card_balance",]

def main():
    input_dir = Path(sys.argv[1]).resolve() / "input"
    lake = input_dir / "lake"
    for table in TABLES:
        out_dir = lake / "full" / table
        out_dir.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(input_dir /f"{table}.csv")
        df.to_parquet(out_dir/"part-0.parquet", index=False)
        print(f"{table}: {len(df)} rows, {df.shape[1]} columns", flush=True)
    
    description = pd.read_csv(input_dir / "HomeCredit_columns_description.csv", encoding="latin-1")
    lines = ["# Data dictionary", ""]
    for _,row in description.iterrows():
        text = f"- '{row['Table']}'.'{row['Row']}' : {row['Description']}"
        if pd.notna(row.get("Special")):
            text += f"({row['Special']})"
        lines.append(text)
    
    (lake/"DATA_DICTIONARY.md").write_text("\n".join(lines))
    print("wrote DATA_DICTIONARY.md")
    
if __name__ == "__main__":
    main()