#Make a smaller, sampled copy of the Elo parquet lake.
import sys
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import argparse

TRANSACTIONS = ["historical_transactions", "new_merchant_transactions"]

def table_file(lake, table):
    return lake / table / "part-0.parquet"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    source, target = Path(args.source), Path(args.target)
    fraction, seed = args.fraction, args.seed
    if not 0 < fraction <= 1:
        sys.exit("--fraction must be between 0 and 1")
    if source.resolve() == target.resolve():
        sys.exit("Source lake and target lake must be different folders")
    # Sampling the cards
    train = pq.read_table(table_file(source, "train"))
    rows = np.sort(np.random.default_rng(seed).choice(len(train), size=round(len(train) * fraction), replace=False))
    train = train.take(pa.array(rows))
    (target / "train").mkdir(parents=True, exist_ok=True)
    pq.write_table(train, table_file(target, "train"))
    card_ids = train.column("card_id").combine_chunks()
    print(f"train: kept {len(train):,d} cards (fraction {fraction}, seed {seed})", flush=True)
    # Keep only the transactions of those cards
    merchants_used = set()
    for table in TRANSACTIONS:
        print(f"{table}: filtering", flush=True)
        reader = pq.ParquetFile(table_file(source, table))
        (target / table).mkdir(parents=True, exist_ok=True)
        with pq.ParquetWriter(table_file(target, table), reader.schema_arrow) as writer:
            for batch in reader.iter_batches(batch_size=1_000_000):
                batch = batch.filter(pc.is_in(batch.column("card_id"), value_set=card_ids))
                found = pc.drop_null(pc.unique(batch.column("merchant_id")))
                merchants_used.update(found.to_pylist())
                writer.write_batch(batch)
    # Keep only the merchants those transactions use
    merchants = pq.read_table(table_file(source, "merchants"))
    keep = pa.array(sorted(merchants_used), type=merchants.schema.field("merchant_id").type)
    merchants = merchants.filter(pc.is_in(merchants.column("merchant_id"), value_set=keep))
    (target / "merchants").mkdir(parents=True, exist_ok=True)
    pq.write_table(merchants, table_file(target, "merchants"))
    print()
    for table in ["train", *TRANSACTIONS, "merchants"]:
        meta = pq.ParquetFile(table_file(target, table)).metadata
        print(f"{table:28s} {meta.num_rows:>12,d} rows  {meta.num_columns:>2d} columns")
        
if __name__ == "__main__":
    main()