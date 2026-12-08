# data_loader.py
# This file loads all data files used across the dashboard
# Cached so large files (like the 840K-row dataset) only load once

import streamlit as st
import pandas as pd
import json
import pickle
from pathlib import Path

# Paths are relative to the project root (Final-Year-Project2)
# Streamlit is run from inside /dashboard, so we go one level up
BASE_DIR = Path(__file__).resolve().parent.parent.parent

DATA_PATH = BASE_DIR / "Data" / "master_transformed.parquet"
O3_DIR = BASE_DIR / "SeverityClassificationOutputs"
SPATIAL_DIR = BASE_DIR / "SpatialOutputs"
TEMPORAL_DIR = BASE_DIR / "TemporalOutputs"


@st.cache_data
def load_master_data():
    """Loads the main cleaned/transformed dataset - cached so it only reads once."""
    try:
        return pd.read_parquet(DATA_PATH)
    except FileNotFoundError:
        st.error(f"Could not find master_transformed.parquet at {DATA_PATH}")
        return None


@st.cache_resource
def load_o3_model():
    """Loads the trained XGBoost model + encoders needed for LIVE prediction on Page 4.
    Uses joblib.load since some files were saved with joblib.dump, not plain pickle.
    Uses cache_resource (not cache_data) since this is a model object, not a dataframe."""
    import joblib
    model_bundle = {}
    try:
        model_bundle["model"] = joblib.load(O3_DIR / "o3_xgboost_model.pkl")
        model_bundle["target_encoder"] = joblib.load(O3_DIR / "target_encoder.pkl")
        model_bundle["feature_encoding_info"] = joblib.load(O3_DIR / "feature_encoding_info.pkl")
        model_bundle["shap_values"] = joblib.load(O3_DIR / "shap_values.pkl")
        model_bundle["shap_sample_data"] = joblib.load(O3_DIR / "shap_sample_data.pkl")
    except FileNotFoundError as e:
        st.error(f"Missing O3 model file: {e.filename}")
    return model_bundle


@st.cache_data
def load_o3_outputs():
    """Loads O3 (Combined Factor Influence) supporting outputs - reports, findings, importance."""
    outputs = {}
    try:
        outputs["classification_report"] = pd.read_csv(O3_DIR / "classification_report.csv")
        outputs["shap_overall_importance"] = pd.read_csv(O3_DIR / "shap_overall_importance.csv")
        outputs["shap_interaction_pairs_ranked"] = pd.read_csv(O3_DIR / "shap_interaction_pairs_ranked.csv")
        with open(O3_DIR / "o3_findings_summary.json") as f:
            outputs["findings_summary"] = json.load(f)
    except FileNotFoundError as e:
        st.error(f"Missing O3 output file: {e.filename}")
    return outputs


@st.cache_data
@st.cache_data
def load_spatial_outputs():
    """Loads Spatial outputs needed for Page 3 (curated/static, no live model)."""
    outputs = {}
    try:
        outputs["predictions"] = pd.read_csv(SPATIAL_DIR / "FINAL_winning_predictions_spatial.csv")
        outputs["shootout_comparison"] = pd.read_csv(SPATIAL_DIR / "shootout_comparison_spatial.csv")
        outputs["gwrf_predictions"] = pd.read_csv(SPATIAL_DIR / "gwrf_predictions.csv")
        outputs["xgb_predictions"] = pd.read_csv(SPATIAL_DIR / "xgb_predictions.csv")
        outputs["standard_rf_predictions"] = pd.read_csv(SPATIAL_DIR / "standard_rf_predictions.csv")
        with open(SPATIAL_DIR / "france_department_boundaries.geojson") as f:
            outputs["geojson"] = json.load(f)
        import joblib
        outputs["neighbor_map"] = joblib.load(SPATIAL_DIR / "neighbor_map.pkl")
    except FileNotFoundError as e:
        st.error(f"Missing Spatial output file: {e.filename}")
    return outputs


@st.cache_data
def load_temporal_outputs():
    """Loads Temporal outputs needed for Page 2 (curated/static, no live model)."""
    outputs = {}
    try:
        outputs["winning_predictions"] = pd.read_csv(TEMPORAL_DIR / "FINAL_winning_predictions.csv")
        outputs["shootout_comparison"] = pd.read_csv(TEMPORAL_DIR / "shootout_comparison.csv")
        outputs["stl_components"] = pd.read_csv(TEMPORAL_DIR / "stl_components.csv")
        outputs["stl_gru_predictions"] = pd.read_csv(TEMPORAL_DIR / "stl_gru_predictions.csv")
        outputs["sarima_lstm_predictions"] = pd.read_csv(TEMPORAL_DIR / "sarima_lstm_predictions.csv")
        outputs["cnn_bilstm_predictions"] = pd.read_csv(TEMPORAL_DIR / "cnn_bilstm_predictions.csv")
    except FileNotFoundError as e:
        st.error(f"Missing Temporal output file: {e.filename}")
    return outputs


@st.cache_data
def get_overview_stats(df):
    """Precomputes dataset-level summary stats for the Overview page.
    Written defensively since exact column names weren't confirmed - 
    will report which stats it couldn't find so we can fix names if needed."""
    stats = {}
    missing = []

    stats["total_records"] = len(df)
    stats["total_columns"] = df.shape[1]

    if "severity" in df.columns:
        severity_pct = (df["severity"].value_counts(normalize=True) * 100).round(2)
        stats["severity_split"] = severity_pct.to_dict()
    else:
        missing.append("severity")

    if "year" in df.columns:
        stats["year_range"] = (int(df["year"].min()), int(df["year"].max()))
    else:
        missing.append("year")

    dept_col = None
    for candidate in ["department", "department_name", "dept"]:
        if candidate in df.columns:
            dept_col = candidate
            break
    if dept_col:
        stats["department_count"] = df[dept_col].nunique()
    else:
        missing.append("department (or department_name/dept)")

    stats["_missing_columns"] = missing
    return stats

@st.cache_resource
def load_temporal_model():
    """Loads the trained STL+GRU model and residual scaler for live forecasting on Page 2."""
    import joblib
    bundle = {}
    try:
        import tensorflow as tf
        bundle["model"] = tf.keras.models.load_model(TEMPORAL_DIR / "winning_model_stl_gru.keras")
    except Exception as e:
        st.error(f"Could not load STL+GRU model: {e}")
    try:
        bundle["residual_scaler"] = joblib.load(TEMPORAL_DIR / "residual_scaler.pkl")
    except Exception as e:
        st.error(f"Could not load residual scaler: {e}")
    return bundle