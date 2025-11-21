# dashboard/app.py

import streamlit as st
import pandas as pd
from pathlib import Path
import joblib
import numpy as np

# Paths
ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"

st.set_page_config(page_title="Agent Performance Analytics", layout="wide")
st.title("Agent Performance Analytics Dashboard")

# --- Load processed data ---
if (PROC / "processed_features.parquet").exists():
    df = pd.read_parquet(PROC / "processed_features.parquet")
    st.subheader("Processed Data Sample")
    st.dataframe(df.head())
else:
    st.warning("No processed features found. Run preprocess.py first.")

# --- Show agent clusters ---
if (PROC / "agent_clusters.parquet").exists():
    clusters = pd.read_parquet(PROC / "agent_clusters.parquet")
    st.subheader("Agent Clusters Sample")
    st.dataframe(clusters.head())
else:
    st.info("Run cluster_behavior.py to generate agent clusters.")

# --- Show model insights ---
st.subheader("Model Insights")

classifier_file = MODELS / "rf_classifier.joblib"
regressor_file = MODELS / "rf_regressor.joblib"

if classifier_file.exists():
    st.success("Classifier model found")
    model = joblib.load(classifier_file)
    if st.button("Show top 20 feature importances (Classifier)"):
        importances = model.feature_importances_
        feature_names = df.select_dtypes(include=[np.number]).columns.tolist()
        imp_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values("Importance", ascending=False).head(20)
        st.dataframe(imp_df)
elif regressor_file.exists():
    st.success("Regressor model found")
    model = joblib.load(regressor_file)
    st.info("Feature importances not displayed for regressor by default")
else:
    st.info("No trained model found. Run train_model.py first.")

# --- Summary report ---
if (ROOT / "reports" / "agent_summary.csv").exists():
    report = pd.read_csv(ROOT / "reports" / "agent_summary.csv")
    st.subheader("Agent Evaluation Summary")
    st.dataframe(report.head())
else:
    st.info("Run evaluate_agents.py to generate evaluation report")
