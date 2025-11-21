# src/ingest/ingest_data.py

import pandas as pd
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

# Your exact dataset name
FNAME = RAW / "DataScientist.csv"


def infer_reader(path: Path):
    """Reads any file based on extension."""
    suf = path.suffix.lower()

    if suf == ".csv":
        return pd.read_csv(path)

    if suf in (".parquet", ".pq"):
        return pd.read_parquet(path)

    if suf in (".xlsx", ".xls"):
        return pd.read_excel(path)

    if suf == ".json":
        return pd.read_json(path, lines=True)

    raise ValueError(f"Unsupported file type: {suf}")


def main():
    print(f"\nReading file: {FNAME}\n")

    df = infer_reader(FNAME)

    print("--- HEAD ---")
    print(df.head().to_string())

    print("\n--- INFO ---")
    print(df.info())

    print("\n--- DTYPES ---")
    print(df.dtypes)

    # Save processed versions
    parquet_path = PROC / "raw_parquet.parquet"
    df.to_parquet(parquet_path, index=False)
    print(f"\nSaved processed parquet → {parquet_path}")

    sample_path = PROC / "sample.csv"
    df.sample(min(5000, len(df))).to_csv(sample_path, index=False)
    print(f"Saved sample CSV → {sample_path}")


if __name__ == "__main__":
    main()
