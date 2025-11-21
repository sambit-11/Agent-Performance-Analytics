# src/models/train_model.py

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, mean_squared_error
import joblib
import numpy as np

# Paths
ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
MODELS.mkdir(parents=True, exist_ok=True)

FEATURES_FILE = PROC / "processed_features.parquet"


def load_features():
    """Load processed features."""
    if FEATURES_FILE.exists():
        return pd.read_parquet(FEATURES_FILE)
    raise FileNotFoundError("Run preprocess.py first.")


def choose_target(df):
    """Heuristic target selection."""
    candidates = ['success', 'label', 'churn', 'is_churn', 'outcome', 'reward']
    lower = [c.lower() for c in df.columns]
    for t in candidates:
        if t in lower:
            return df.columns[lower.index(t)]
    # fallback numeric
    nums = df.select_dtypes(include=['number']).columns.tolist()
    for n in nums:
        if n != 'agent_event_count':
            return n
    return None


def main():
    df = load_features()
    target = choose_target(df)
    if target is None:
        raise ValueError("No target column found. Please set manually.")
    print("Using target:", target)

    X = df.select_dtypes(include=['number']).drop(columns=[target], errors='ignore')
    y = df[target].fillna(0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    if y.nunique() <= 10 and y.dtype != float:
        print("Training classifier...")
        model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        print(classification_report(y_test, preds))
        joblib.dump(model, MODELS / "rf_classifier.joblib")
        print("Saved classifier model → rf_classifier.joblib")
    else:
        print("Training regressor...")
        model = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        print("RMSE:", rmse)
        joblib.dump(model, MODELS / "rf_regressor.joblib")
        print("Saved regressor model → rf_regressor.joblib")


if __name__ == "__main__":
    main()
