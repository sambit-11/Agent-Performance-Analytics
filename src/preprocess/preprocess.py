# src/preprocess/preprocess.py

import pandas as pd
import numpy as np
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

RAW_PARQUET = PROC / "raw_parquet.parquet"


def load_df():
    """Load processed parquet, fallback to raw CSV."""
    if RAW_PARQUET.exists():
        return pd.read_parquet(RAW_PARQUET)

    csv = PROC / "DataScientist.csv"
    if csv.exists():
        return pd.read_csv(csv)

    raise FileNotFoundError("No processed raw file found. Run ingest first.")


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning: trim strings, parse dates, fill missing values."""

    # Trim whitespace from string columns
    for c in df.select_dtypes(include=["object"]).columns:
        df[c] = df[c].astype(str).str.strip()

    # Parse timestamp-like columns
    for c in df.columns:
        if "time" in c.lower() or "date" in c.lower():
            try:
                df[c] = pd.to_datetime(df[c], errors="coerce")
            except Exception:
                pass

    # Fill missing values
    for c in df.columns:
        if df[c].dtype in ["float64", "int64"]:
            df[c] = df[c].fillna(df[c].median())
        else:
            df[c] = df[c].fillna("unknown")

    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features like agent counts, rolling stats, categorical encodings."""

    # Count of events per agent
    if "agent_id" in df.columns:
        counts = df.groupby("agent_id").size().rename("agent_event_count")
        df = df.merge(counts, on="agent_id", how="left")

    # Rolling mean for numeric columns with 'reward', 'score', or 'value'
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        if any(k in col.lower() for k in ["reward", "score", "value"]):
            if "agent_id" in df.columns:
                df[f"{col}_cummean"] = (
                    df.groupby("agent_id")[col].transform("expanding").mean().fillna(df[col])
                )

    # Encode categorical counts
    for c in df.select_dtypes(include=["object"]).columns:
        if df[c].nunique() < 100 and "agent_id" in df.columns:
            vc = df.groupby(["agent_id", c]).size().rename("cnt").reset_index()
            pivot = vc.pivot(index="agent_id", columns=c, values="cnt").fillna(0)
            pivot.columns = [f"{c}_cnt_{str(col)}" for col in pivot.columns]
            df = df.merge(pivot.reset_index(), on="agent_id", how="left")

    return df


def main():
    df = load_df()
    print(f"Loaded {len(df)} rows")

    df = basic_clean(df)
    df = add_features(df)

    out = PROC / "processed_features.parquet"
    df.to_parquet(out, index=False)
    print(f"Wrote processed features to {out}")


if __name__ == "__main__":
    main()
