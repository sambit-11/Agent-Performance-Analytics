Agent Performance Analytics

Overview:
This project analyzes agent performance using a full data science pipeline, from raw data ingestion to machine learning, clustering, evaluation, and interactive dashboards. It leverages Python, Pandas, NumPy, Scikit-learn, and Streamlit to generate actionable insights.

Pipeline:

Data Ingestion: Raw datasets are imported from CSV, cleaned, and converted to Parquet for faster processing.

Preprocessing & Feature Engineering: Handles missing values, encodes categorical variables, creates agent-level features, and performs timestamp conversions.

Modeling: Automatically trains Random Forest Classifier or Regressor based on target type, with evaluation metrics (RMSE, classification reports).

Clustering: Groups agents using KMeans with PCA-based dimensionality reduction for behavior segmentation.

Evaluation: Generates agent-level summaries and performance metrics for actionable reporting.

Interactive Dashboard: Streamlit app displays processed data, cluster visualizations, model insights, and evaluation reports in real-time.

Key Skills & Tools:
Python, Pandas, NumPy, Scikit-learn, Joblib, Streamlit, Parquet, PCA, KMeans, Feature Engineering, Data Visualization