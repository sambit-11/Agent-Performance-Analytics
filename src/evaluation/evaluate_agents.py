# src/evaluation/evaluate_agents.py

import pandas as pd
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

FEATURES_FILE = PROC / "processed_features.parquet"


def main():
    if not FEATURES_FILE.exists():
        raise FileNotFoundError("Run preprocess.py first.")

    df = pd.read_parquet(FEATURES_FILE)

    # Generate summary per agent
    if "agent_id" in df.columns:
        summary = df.groupby("agent_id").agg({
            'agent_event_count': 'max'
        }).reset_index()
    else:
        summary = pd.DataFrame({'rows': [len(df)]})

    # Save report
    report_file = REPORTS / "agent_summary.csv"
    summary.to_csv(report_file, index=False)
    print(f"Saved evaluation report → {report_file}")


if __name__ == "__main__":
    main()
