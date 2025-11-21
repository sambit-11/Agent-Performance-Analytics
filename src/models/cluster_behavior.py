# src/models/cluster_behavior.py

import pandas as pd
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import joblib
import numpy as np

# Paths
ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
MODELS.mkdir(parents=True, exist_ok=True)

FEATURES_FILE = PROC / "processed_features.parquet"


def main(n_clusters=4):
    if not FEATURES_FILE.exists():
        raise FileNotFoundError("Run preprocess.py first.")

    df = pd.read_parquet(FEATURES_FILE)

    # Aggregate by agent_id if exists
    if "agent_id" in df.columns:
        agg = df.groupby("agent_id").mean()
    else:
        agg = df.select_dtypes(include=[np.number]).fillna(0)

    X = agg.select_dtypes(include=[np.number]).fillna(0)

    # Reduce dimensionality for clustering
    n_components = min(20, X.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X)

    # KMeans clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_pca)

    agg = agg.reset_index()
    agg['cluster'] = labels

    # Save results
    clusters_file = PROC / "agent_clusters.parquet"
    agg.to_parquet(clusters_file, index=False)
    joblib.dump(kmeans, MODELS / "kmeans.joblib")
    print(f"Saved clusters → {clusters_file} and KMeans model → kmeans.joblib")


if __name__ == "__main__":
    main()
