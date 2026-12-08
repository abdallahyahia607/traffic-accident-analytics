# Combined Factor Influence page (O3) - static findings header + live prediction (later)
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import streamlit as st
from utils.styling import apply_global_style, page_header
from utils.data_loader import load_o3_outputs

import pandas as pd
import plotly.graph_objects as go
import numpy as np

st.set_page_config(page_title="Combined Factors", layout="wide")
apply_global_style()

page_header("Combined Factor Influence", "Objective 2")

o3_data = load_o3_outputs()
findings = o3_data.get("findings_summary", {})
model_perf = findings.get("Model Performance", {})

# --- Component 1: Headline metrics ---
st.subheader("Model Performance")

col1, col2 = st.columns(2)
col1.metric("Overall Accuracy", model_perf.get("Overall Accuracy", "N/A"))
col2.metric("Macro F1-Score", model_perf.get("Macro F1-Score", "N/A"))

st.caption(f"Best performing class: {model_perf.get('Best Performing Class', 'N/A')}")
st.caption(f"Weakest performing class: {model_perf.get('Weakest Performing Class', 'N/A')}")

st.divider()

# --- Component 2: Per-class F1 comparison ---
st.subheader("Performance By Severity Class")

classification_report = o3_data.get("classification_report")
if classification_report is not None:
    classification_report = classification_report.rename(columns={
        "Unnamed: 0": "Class",
        "precision": "Precision",
        "recall": "Recall",
        "f1-score": "F1-Score",
        "support": "Support",
    })

    # Remove accuracy, macro avg, and weighted avg rows
    classification_report = classification_report[
        ~classification_report["Class"].isin(["accuracy", "macro avg", "weighted avg"])
    ]

    # Remove Support column
    classification_report = classification_report.drop(columns=["Support"])

    st.dataframe(classification_report, use_container_width=True, hide_index=True)
else:
    st.warning("Classification report not available.")

st.divider()

# --- Component 3: Global SHAP summary chart ---
st.subheader("What Drives Crash Severity Overall")

import plotly.express as px

shap_importance = o3_data.get("shap_overall_importance")

if shap_importance is not None:
    top15 = shap_importance.head(15).sort_values("mean_abs_shap", ascending=True)

    top_factor = shap_importance.iloc[0]["feature"]
    st.caption(
        f"Urban location, road type, and traffic flow are the strongest predictors of crash "
        f"severity - **{top_factor}** has by far the largest impact on the model's predictions."
    )

    fig = px.bar(
        top15,
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        labels={"mean_abs_shap": "Mean |SHAP value| (Average Impact on Severity Prediction)", "feature": ""},
    )
    fig.update_traces(marker_color="#1D9E75")
    fig.update_layout(height=500, margin=dict(l=10, r=10, t=10, b=10))

    st.plotly_chart(fig, use_container_width=True)
else:
    st.warning("SHAP importance data not available.")

st.divider()

# --- Component 4: Factor interaction analysis ---
st.subheader("How Factors Combine to Influence Severity")
st.caption(
    "Individual factor importance (above) doesn't show whether risk changes when factors "
    "occur together. This section tests that directly - retrained on the top 15 features "
    "for a focused interaction analysis."
)

o3_dir_path = Path(__file__).resolve().parent.parent.parent / "O3Outputs"
heatmap_path = o3_dir_path / "shap_interaction_heatmap.png"

col_img, col_table = st.columns([1, 1])

with col_img:
    st.markdown("**Interaction Strength Heatmap**")

    interaction_pairs = o3_data.get("shap_interaction_pairs_ranked")
    if interaction_pairs is not None:
        # Build a symmetric feature x feature matrix from the ranked pairs
        features = sorted(set(interaction_pairs["feature_1"]) | set(interaction_pairs["feature_2"]))
        matrix = pd.DataFrame(0.0, index=features, columns=features)

        for _, row in interaction_pairs.iterrows():
            f1, f2, strength = row["feature_1"], row["feature_2"], row["interaction_strength"]
            matrix.loc[f1, f2] = strength
            matrix.loc[f2, f1] = strength

        fig = go.Figure(data=go.Heatmap(
            z=matrix.values,
            x=matrix.columns,
            y=matrix.index,
            colorscale=[[0, "#FFFFFF"], [1, "#1D9E75"]],
            hoverongaps=False,
            hovertemplate="%{y} × %{x}<br>Interaction: %{z:.4f}<extra></extra>",
        ))
        fig.update_layout(
            height=500,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(tickangle=-45, tickfont=dict(size=9)),
            yaxis=dict(tickfont=dict(size=9)),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Interaction data not available to build heatmap.")

    with col_table:
        st.markdown("**Ranked Interaction Pairs**")
        interaction_pairs = o3_data.get("shap_interaction_pairs_ranked")
        if interaction_pairs is not None:
            interaction_pairs = interaction_pairs.rename(columns={
                "feature_1": "Feature 1",
                "feature_2": "Feature 2",
                "interaction_strength": "Interaction Strength",
            })
            interaction_pairs.index = range(1, len(interaction_pairs) + 1)
            interaction_pairs.index.name = "No."
            st.dataframe(interaction_pairs, use_container_width=True, height=400)
        else:
            st.warning("Ranked interaction pairs data not available.")

# --- Dual framing based on interaction findings ---
from utils.styling import dual_framing

interaction_pairs_raw = o3_data.get("shap_interaction_pairs_ranked")

if interaction_pairs_raw is not None:
    ranked = interaction_pairs_raw.reset_index(drop=True)
    ranked.index = range(1, len(ranked) + 1)  # rank = row position

    top_pair = ranked.iloc[0]
    top_f1 = top_pair["feature_1"].replace("_", " ")
    top_f2 = top_pair["feature_2"].replace("_", " ")
    top_strength = top_pair["interaction_strength"]

    # Identify literature-backed pairs and find their actual rank in this dataset
    LITERATURE_PAIRS = [
        ("lighting", "traffic_flow"),
        ("has_pedestrian", "location_type"),
        ("collision_type_Head-On", "traffic_flow"),
        ("persons_involved", "road_type"),
    ]

    lit_results = []
    for kw1, kw2 in LITERATURE_PAIRS:
        match = ranked[
            (ranked["feature_1"].str.contains(kw1, case=False) & ranked["feature_2"].str.contains(kw2, case=False)) |
            (ranked["feature_1"].str.contains(kw2, case=False) & ranked["feature_2"].str.contains(kw1, case=False))
        ]
        if not match.empty:
            rank = match.index[0]
            f1, f2 = match.iloc[0]["feature_1"], match.iloc[0]["feature_2"]
            lit_results.append((f1.replace("_", " "), f2.replace("_", " "), rank))

    lit_summary = "; ".join([f"{f1} × {f2} (rank {r} of {len(ranked)})" for f1, f2, r in lit_results])

    dual_framing(
        authority_text=(
            f"The strongest combined-risk pattern identified is <strong>{top_f1}</strong> occurring together with "
            f"<strong>{top_f2}</strong> (interaction strength {top_strength:.4f}) — enforcement and infrastructure "
            f"review should prioritise this specific combination over treating either factor in isolation. "
        ),
        commuter_text=(
            f"Be especially cautious when <strong>{top_f1.lower()}</strong> and <strong>{top_f2.lower()}</strong> "
            f"occur together - this combination showed the strongest link to accident severity in this dataset. "
        ),
    )
else:
    st.warning("Interaction data not available for personalized guidance.")

st.divider()

# --- Component 5: Live prediction input form ---
st.subheader("Try It Yourself: Build a Scenario")
st.caption(
    "Set the conditions below to see how these factors combine to predict severity for a "
    "specific case - the live counterpart to the interaction analysis above."
)

from utils.data_loader import load_o3_model

o3_model_bundle = load_o3_model()
encoding_info = o3_model_bundle.get("feature_encoding_info", {})
category_values = encoding_info.get("category_values", {})

# Remove placeholder/data-quality values that aren't meaningful scenario choices
EXCLUDED_VALUES = {"Missing", "Unknown/Not Recorded"}

# Fixed defaults for features not exposed in the simplified form
FIXED_DEFAULTS = {
    "road_profile": "Flat",
    "road_alignment": "Straight",
    "accident_location": "On Main Road",
    "intersection_type": "No Intersection",
    "day_of_week": "Friday",
    "season": "Summer",
    "time_of_day": "Afternoon",
    "weekend": "Weekday",
}


def build_input_row(selections, encoding_info):
    """Assembles a single model-ready row matching the exact 100-column structure."""
    final_columns = encoding_info["final_columns"]
    categorical_cols = encoding_info["categorical_cols"]
    numeric_cols = encoding_info["numeric_cols"]

    row = {col: 0 for col in final_columns}

    for col in categorical_cols:
        value = selections.get(col)
        dummy_col = f"{col}_{value}"
        if dummy_col in row:
            row[dummy_col] = 1

    for col in numeric_cols:
        if col in row:
            row[col] = selections.get(col)

    return pd.DataFrame([row])[final_columns]


def clean_options(col_name, fallback):
    values = category_values.get(col_name, fallback)
    filtered = [v for v in values if v not in EXCLUDED_VALUES]
    return filtered if filtered else fallback


# --- Prediction input form ---
with st.form("prediction_form"):
    form_col1, form_col2 = st.columns(2)

    with form_col1:
        location_type = st.selectbox(
            "Location Type",
            category_values.get("location_type", ["Inside Urban Area"]),
            index=0
        )

        road_type = st.selectbox(
            "Road Type",
            clean_options("road_type", ["Communal Way"]),
            index=0
        )

        traffic_flow_options = clean_options(
            "traffic_flow",
            ["Two-Way"]
        )

        traffic_flow = st.selectbox(
            "Traffic Flow",
            traffic_flow_options,
            index=traffic_flow_options.index("Two-Way")
            if "Two-Way" in traffic_flow_options else 0
        )

        collision_type = st.selectbox(
            "Collision Type",
            clean_options("collision_type", ["Other Collision"]),
            index=0
        )

        has_pedestrian = st.selectbox(
            "Pedestrian Involved",
            category_values.get("has_pedestrian", ["No", "Yes"]),
            index=0
        )

    with form_col2:
        lighting_options = category_values.get(
            "lighting",
            ["Broad Daylight"]
        )

        lighting = st.selectbox(
            "Lighting",
            lighting_options,
            index=lighting_options.index("Broad Daylight")
            if "Broad Daylight" in lighting_options else 0
        )

        road_surface_options = clean_options(
            "road_surface",
            ["Dry"]
        )

        road_surface = st.selectbox(
            "Road Surface",
            road_surface_options,
            index=road_surface_options.index("Dry")
            if "Dry" in road_surface_options else 0
        )

        weather_options = clean_options(
            "weather",
            ["Clear"]
        )

        weather = st.selectbox(
            "Weather",
            weather_options,
            index=weather_options.index("Clear")
            if "Clear" in weather_options else 0
        )

        persons_involved = st.number_input(
            "Persons Involved",
            min_value=1,
            max_value=10,
            value=2
        )

        crash_hour = st.number_input(
            "Crash Hour (0-23)",
            min_value=0,
            max_value=23,
            value=14
        )

    submitted = st.form_submit_button("Predict Severity")


# --- Prediction result ---
if submitted:
    selections = {
        "location_type": location_type,
        "road_type": road_type,
        "traffic_flow": traffic_flow,
        "collision_type": collision_type,
        "has_pedestrian": has_pedestrian,
        "lighting": lighting,
        "road_surface": road_surface,
        "weather": weather,
        "persons_involved": persons_involved,
        "crash_hour": crash_hour,
        **FIXED_DEFAULTS,
    }

    model = o3_model_bundle.get("model")
    target_encoder = o3_model_bundle.get("target_encoder")

    if model is not None and target_encoder is not None:

        # Build model-ready input
        X_input = build_input_row(
            selections,
            encoding_info
        )

        # Generate prediction and probabilities
        pred_class_idx = model.predict(X_input)[0]
        pred_proba = model.predict_proba(X_input)[0]

        # Convert predicted class back to readable label
        pred_label = target_encoder.inverse_transform(
            [pred_class_idx]
        )[0]

        # Display predicted severity
        st.markdown(
            f"### Predicted Severity: **{pred_label}**"
        )

        # Prepare probability data
        proba_df = pd.DataFrame({
            "Severity": target_encoder.classes_,
            "Confidence": pred_proba,
        }).sort_values(
            "Confidence",
            ascending=True
        )

        # Create probability chart
        fig_proba = px.bar(
            proba_df,
            x="Confidence",
            y="Severity",
            orientation="h",
            labels={
                "Confidence": "Predicted probability",
                "Severity": ""
            },
            range_x=[0, 1],
        )

        fig_proba.update_traces(
            marker_color="#1D9E75"
        )

        fig_proba.update_layout(
            height=250,
            margin=dict(
                l=10,
                r=10,
                t=10,
                b=10
            )
        )

        st.plotly_chart(
            fig_proba,
            use_container_width=True
        )

    else:
        st.error(
            "Model or target encoder not available - check O3Outputs files."
        ) 