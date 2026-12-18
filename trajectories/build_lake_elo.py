# Convert the Elo Merchant Category Recommendation CSV files into a parquet table
import sys
from pathlib import Path
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

STRING = pa.string()
INT = pa.int64()
FLOAT = pa.float64()

TRANSACTION_TYPES = {
    "authorized_flag": STRING,
    "card_id": STRING,
    "city_id": INT,
    "category_1": STRING,
    "installments": INT,
    "category_3": STRING,
    "merchant_category_id": INT,
    "merchant_id": STRING,
    "month_lag": INT,
    "purchase_amount": FLOAT,
    "purchase_date": STRING,
    "category_2": FLOAT,
    "state_id": INT,
    "subsector_id": INT,
}

SMALL_TABLES = {
    "train": "train.csv",
    "merchants": "merchants.csv",
}
BIG_TABLES = {
    "historical_transactions": "historical_transactions.csv",
    "new_merchant_transactions": "new_merchant_transactions.csv",
}

def target_path(out, table):
    folder = out / table
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "part-0.parquet"

def convert_small(raw, out, table, filename):
    options = pacsv.ConvertOptions(column_types = {"card_id" : STRING, "merchant_id" : STRING}, strings_can_be_null = True)
    data = pacsv.read_csv(raw / filename, convert_options=options)
    pq.write_table(data, target_path(out, table))
    
def convert_big(raw, out, table, filename, train_ids=None):
        options = pacsv.ConvertOptions(column_types=TRANSACTION_TYPES, strings_can_be_null=True)
        reader = pacsv.open_csv(raw / filename, read_options=pacsv.ReadOptions(block_size=1 << 26), convert_options=options)
        with pq.ParquetWriter(target_path(out, table), reader.schema) as writer:
            for batch in reader:
                writer.write_batch(batch)

def write_data_dictionary(raw, lake_dir):
    """Turn Data_Dictionary.xlsx into DATA_DICTIONARY.md (one line per non-empty row)."""
    source = raw / "Data_Dictionary.xlsx"
    if not source.exists():
        print("no Data_Dictionary.xlsx found, skipping the data dictionary")
        return
    try:
        import pandas as pd
        sheets = pd.read_excel(source, sheet_name=None, header=None)
    except ImportError:
        print("pandas/openpyxl missing, skipping the data dictionary")
        return
    lines = ["# Data dictionary", ""]
    for sheet, frame in sheets.items():
        lines += [f"## {sheet}", ""]
        for _, row in frame.dropna(how="all").iterrows():
            cells = [str(value).strip() for value in row if str(value) != "nan"]
            lines.append("- " + " : ".join(cells))
        lines.append("")
    (lake_dir / "DATA_DICTIONARY.md").write_text("\n".join(lines))
    print("wrote DATA_DICTIONARY.md")              

def main():
    if len(sys.argv) != 3:
        sys.exit("usage: python build_lake_elo.py RAW_FOLDER OUT_FOLDER")
    raw, out_root = Path(sys.argv[1]), Path(sys.argv[2])
    for filename in [*SMALL_TABLES.values(), *BIG_TABLES.values()]:
        if not (raw / filename).exists():
            sys.exit(f"missing file: {raw / filename}")

    for table, filename in SMALL_TABLES.items():
        print(f"{table}: converting", flush=True)
        convert_small(raw, out_root, table, filename)
    for table, filename in BIG_TABLES.items():
        print(f"{table}: converting (streaming)", flush=True)
        convert_big(raw, out_root, table, filename)

    print()
    for table in [*SMALL_TABLES, *BIG_TABLES]:
        meta = pq.ParquetFile(out_root / table / "part-0.parquet").metadata
        print(f"{table:28s} {meta.num_rows:>12,d} rows  {meta.num_columns:>2d} columns")
        
    write_data_dictionary(raw, out_root.parent)

if __name__ == "__main__":
    main()
                
            