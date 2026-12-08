# Spatial Patterns page (O2) - headline findings header
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd
from utils.styling import apply_global_style, page_header
from utils.data_loader import load_spatial_outputs

import plotly.express as px

st.set_page_config(page_title="Spatial Patterns", layout="wide")
apply_global_style()

page_header("Spatial Analysis", "Objective 1")

spatial_data = load_spatial_outputs()
shootout_spatial = spatial_data.get("shootout_comparison")

# --- Component 1: Headline findings header ---
st.subheader("Model Performance")

if shootout_spatial is not None:
    if "Rank" in shootout_spatial.columns and "Model" in shootout_spatial.columns and "MAPE (%)" in shootout_spatial.columns:
        winner_row = shootout_spatial.loc[shootout_spatial["Rank"] == 1].iloc[0]

        col1, col2 = st.columns(2)
        col1.metric("Winning model", winner_row["Model"])
        col2.metric("MAPE", f"{winner_row['MAPE (%)']}%")

        st.caption(
            f"The {winner_row['Model']} model achieved the lowest forecast error, confirming that "
            f"accident risk follows learnable, predictable spatial patterns at the department level."
        )
    else:
        st.caption("Raw shootout comparison data (columns didn't match expected structure):")
        st.dataframe(shootout_spatial, use_container_width=True)
else:
    st.error("Could not load shootout_comparison_spatial.csv.")

st.divider()

# --- Component 2: Spatial clustering evidence ---
st.subheader("Confirming Spatial Clustering: Moran's I")
st.caption(
    "Before building any spatial model, I tested whether accident counts genuinely cluster "
    "geographically, or whether their distribution across departments is essentially random."
)

MORANS_I = 0.3611
MORANS_P = 0.002

mi_col1, mi_col2 = st.columns(2)
mi_col1.metric("Moran's I Statistic", f"{MORANS_I}")
mi_col2.metric("P-value", f"{MORANS_P}")

st.markdown(
    f"A Moran's I of **{MORANS_I}** (positive, well above 0) indicates that departments with high "
    f"accident counts tend to be geographically near other high-count departments - not scattered "
    f"randomly. The p-value of **{MORANS_P}** (well below the standard 0.05 threshold) confirms this "
    f"clustering is statistically significant, not due to chance."
)

import plotly.graph_objects as go

fig_gauge = go.Figure(go.Indicator(
    mode="gauge+number",
    value=MORANS_I,
    domain={"x": [0, 1], "y": [0, 1]},
    gauge={
        "axis": {"range": [-1, 1]},
        "bar": {"color": "rgba(0,0,0,0)"},
        "steps": [
            {"range": [-1, 0], "color": "#F5D5C8"},
            {"range": [0, 1], "color": "#D6EDE3"},
        ],
        "threshold": {
            "line": {"color": "#1D9E75", "width": 4},
            "thickness": 0.9,
            "value": MORANS_I,
        },
    },
))
fig_gauge.update_layout(height=250, margin=dict(l=20, r=20, t=20, b=20))
st.plotly_chart(fig_gauge, use_container_width=True)

st.caption("Scale: -1 (strong dispersion) to 0 (random) to +1 (strong clustering)")

st.divider()

# --- Shared data loading for the map-based components below ---
from utils.data_loader import load_master_data

df_master_sp = load_master_data()
geojson_data = spatial_data.get("geojson")
neighbor_map = spatial_data.get("neighbor_map")

# --- Component 3: Model shootout comparison ---
st.subheader("Model Shootout: Why GW-RF Won")
st.caption(
    "Three different spatial modeling approaches were tested. Points closer to the diagonal "
    "line indicate more accurate predictions. Select a model below to isolate its predictions."
)

st.dataframe(shootout_spatial, use_container_width=True, hide_index=True)

gwrf_pred = spatial_data.get("gwrf_predictions")
xgb_pred = spatial_data.get("xgb_predictions")
rf_pred = spatial_data.get("standard_rf_predictions")

if gwrf_pred is not None and xgb_pred is not None and rf_pred is not None:
    max_val = max(
        gwrf_pred["accident_count"].max(), gwrf_pred["predicted_gwrf"].max(),
        xgb_pred["predicted_xgb"].max(), rf_pred["predicted_rf"].max(),
    )

    model_view = st.radio(
        "Show:",
        ["All Models", "GW-RF (Winner)", "Moran's I-Informed XGBoost", "Standard RF"],
        horizontal=True,
    )

    fig_scatter = go.Figure()

    fig_scatter.add_trace(go.Scatter(
        x=[0, max_val], y=[0, max_val], mode="lines",
        name="Perfect Prediction", line=dict(color="#2C2C2A", width=1, dash="dot"),
    ))

    if model_view in ("All Models", "GW-RF (Winner)"):
        fig_scatter.add_trace(go.Scatter(
            x=gwrf_pred["accident_count"], y=gwrf_pred["predicted_gwrf"],
            mode="markers", name="GW-RF (winner)", marker=dict(color="#1D9E75", size=8),
        ))
    if model_view in ("All Models", "Moran's I-Informed XGBoost"):
        fig_scatter.add_trace(go.Scatter(
            x=xgb_pred["accident_count"], y=xgb_pred["predicted_xgb"],
            mode="markers", name="Moran's I-Informed XGBoost", marker=dict(color="#185FA5", size=6, symbol="triangle-up"),
        ))
    if model_view in ("All Models", "Standard RF"):
        fig_scatter.add_trace(go.Scatter(
            x=rf_pred["accident_count"], y=rf_pred["predicted_rf"],
            mode="markers", name="Standard RF", marker=dict(color="#D85A30", size=6, symbol="square"),
        ))

    fig_scatter.update_layout(
        height=500,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Actual Accident Count",
        yaxis_title="Predicted Accident Count",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_scatter, use_container_width=True)
else:
    st.warning("One or more model prediction files could not be loaded.")

st.divider()

# --- Component 5: Department characterization panel (incl. neighbor map) ---
st.subheader("Characterize a Specific Department")
st.caption(
    "Select a department to see it highlighted alongside its geographic neighbors, how its "
    "accident volume compares to the national and neighboring averages, and which conditions "
    "were most elevated relative to their usual share nationally."
)

if df_master_sp is not None and "department" in df_master_sp.columns:
    selected_dept_char = st.selectbox(
        "Department", sorted(df_master_sp["department"].unique()), key="dept_characterization"
    )

    dept_df = df_master_sp[df_master_sp["department"] == selected_dept_char]

    # --- Neighbor map ---
    if geojson_data is not None and neighbor_map is not None:
        dept_counts = df_master_sp["department"].value_counts().reset_index()
        dept_counts.columns = ["department", "count"]
        neighbors = neighbor_map.get(selected_dept_char, [])

        def categorize(dept):
            if dept == selected_dept_char:
                return "Selected"
            elif dept in neighbors:
                return "Neighbor"
            return "Other"

        dept_counts["category"] = dept_counts["department"].apply(categorize)

        fig_highlight = px.choropleth(
            dept_counts, geojson=geojson_data, locations="department",
            featureidkey="properties.nom", color="category",
            color_discrete_map={"Selected": "#D85A30", "Neighbor": "#185FA5", "Other": "#EDEBE3"},
        )
        fig_highlight.update_geos(fitbounds="locations", visible=False)
        fig_highlight.update_layout(height=450, margin=dict(l=0, r=0, t=0, b=0), legend_title="")
        st.plotly_chart(fig_highlight, use_container_width=True)

        neighbor_counts = dept_counts.loc[dept_counts["department"].isin(neighbors), "count"]
        neighbor_avg = neighbor_counts.mean() if len(neighbor_counts) > 0 else 0
    else:
        neighbor_avg = None
        st.warning("Neighbor map or geojson not available - skipping neighbor map.")

    if len(dept_df) > 0:
        national_dept_avg = df_master_sp.groupby("department").size().mean()
        dept_total = len(dept_df)
        pct_diff_dept = ((dept_total - national_dept_avg) / national_dept_avg) * 100

        dc1, dc2, dc3, dc4 = st.columns(4)
        dc1.metric("Total Accidents", f"{dept_total:,}")
        dc2.metric("National Department Average", f"{national_dept_avg:,.0f}")
        dc3.metric("Neighbor Average", f"{neighbor_avg:,.0f}" if neighbor_avg is not None else "N/A")
        dc4.metric("Vs. National Average", f"{pct_diff_dept:+.1f}%")

        if abs(pct_diff_dept) > 10:
            direction_dept = "above" if pct_diff_dept > 0 else "below"
            st.info(f"{selected_dept_char} records notably {direction_dept}-average accident volume ({abs(pct_diff_dept):.1f}%).")

        st.markdown("**Most Elevated Conditions vs Their Usual National Share:**")

        mode_features_dept = ["road_type", "road_profile", "road_alignment", "intersection_type", "location_type", "weather", "has_pedestrian"]
        available_dept_features = [f for f in mode_features_dept if f in dept_df.columns]

        @st.cache_data
        def compute_overall_proportions_dept(_df, features):
            return {f: _df[f].value_counts(normalize=True) for f in features}

        overall_props_dept = compute_overall_proportions_dept(df_master_sp, available_dept_features)

        def render_elevation_row_dept(features):
            cols = st.columns(len(features))
            for i, feature in enumerate(features):
                dept_props = dept_df[feature].value_counts(normalize=True)
                diff = (dept_props - overall_props_dept[feature]).dropna().sort_values(ascending=False)
                with cols[i]:
                    st.markdown(f"**{feature.replace('_', ' ').title()}**")
                    if not diff.empty and diff.iloc[0] > 0:
                        st.caption(diff.index[0])
                        st.caption(f":green[+{diff.iloc[0] * 100:.1f} pts vs average]")
                    else:
                        st.caption("No notable elevation")

        if available_dept_features:
            render_elevation_row_dept(available_dept_features[:4])
            st.markdown("")
            render_elevation_row_dept(available_dept_features[4:])

            st.markdown("")
            st.markdown("**Full Breakdown - Top 3 Conditions Per Factor**")

            def render_breakdown_card_dept(feature):
                top3 = dept_df[feature].value_counts(normalize=True).head(3) * 100
                bar_colors = ["#1D9E75", "#5CBE9A", "#A8DDC8"]
                rows_html = ""
                for i, (label, pct) in enumerate(top3.items()):
                    color = bar_colors[i] if i < len(bar_colors) else "#D3D1C7"
                    rows_html += (
                        f'<div style="margin-bottom: 8px;">'
                        f'<div style="display: flex; justify-content: space-between; font-size: 13px; color: #2C2C2A; margin-bottom: 2px;">'
                        f'<span>{label}</span><span style="font-weight: 600;">{pct:.1f}%</span>'
                        f'</div>'
                        f'<div style="background-color: #EDEBE3; border-radius: 4px; height: 8px; width: 100%;">'
                        f'<div style="background-color: {color}; border-radius: 4px; height: 8px; width: {pct:.1f}%;"></div>'
                        f'</div>'
                        f'</div>'
                    )
                card_html = (
                    f'<div style="border: 1px solid #D3D1C7; border-radius: 8px; padding: 14px; height: 100%;">'
                    f'<div style="font-weight: 700; margin-bottom: 10px; color: #2C2C2A;">{feature.replace("_", " ").title()}</div>'
                    f'{rows_html}'
                    f'</div>'
                )
                st.markdown(card_html, unsafe_allow_html=True)

            breakdown_row1_dept = st.columns(4)
            for i, feature in enumerate(available_dept_features[:4]):
                with breakdown_row1_dept[i]:
                    render_breakdown_card_dept(feature)

            st.markdown("")
            breakdown_row2_dept = st.columns(4)
            for i, feature in enumerate(available_dept_features[4:]):
                with breakdown_row2_dept[i]:
                    render_breakdown_card_dept(feature)

            st.markdown("")

            # --- Top 4 elevated conditions with personalized guidance ---
            dept_elevated_candidates = []
            for feature in available_dept_features:
                dept_props = dept_df[feature].value_counts(normalize=True)
                diff = (dept_props - overall_props_dept[feature]).dropna().sort_values(ascending=False)
                if not diff.empty and diff.iloc[0] > 0:
                    dept_elevated_candidates.append({
                        "feature": feature,
                        "value": diff.index[0],
                        "diff_pts": diff.iloc[0] * 100,
                    })

            dept_top4 = sorted(dept_elevated_candidates, key=lambda x: x["diff_pts"], reverse=True)[:4]

            def has_pedestrian_advice(dept, value):
                if value == "Yes":
                    return {
                        "authority": f"Police in <strong>{dept}</strong> should maintain pedestrian-safety vigilance, given its elevated pedestrian involvement in accidents relative to the national average.",
                        "commuter": f"Pedestrian involvement is more common in <strong>{dept}</strong> than nationally — stay alert for pedestrians if driving here.",
                    }
                else:
                    return {
                        "authority": f"<strong>{dept}</strong> shows a lower-than-usual share of pedestrian-involved accidents compared to the national average — other elevated factors in this department likely warrant higher priority for resource planning.",
                        "commuter": f"Pedestrian involvement is less common in <strong>{dept}</strong> than nationally, though standard caution around pedestrians should still be maintained.",
                    }

            DEPT_FEATURE_ADVICE = {
                "road_type": {
                    "authority": "Patrol and infrastructure planning in <strong>{dept}</strong> should account for its elevated share of accidents on <strong>{value}</strong> roads compared to the national norm.",
                    "commuter": "If you're driving in <strong>{dept}</strong>, more accidents than the national average occur on <strong>{value_lower}</strong> roads here — adjust your speed and following distance accordingly.",
                },
                "road_profile": {
                    "authority": "Fire and rescue teams operating in <strong>{dept}</strong> should anticipate the terrain-related response challenges linked to its elevated share of <strong>{value}</strong> road profiles.",
                    "commuter": "Roads in <strong>{dept}</strong> are more often <strong>{value_lower}</strong> than the national average — adjust your braking and speed for this terrain.",
                },
                "road_alignment": {
                    "authority": "Police in <strong>{dept}</strong> should prioritise enforcement along <strong>{value}</strong> sections, given their elevated share of accidents relative to the national norm.",
                    "commuter": "<strong>{dept}</strong> has more <strong>{value_lower}</strong> road sections involved in accidents than the national average — take extra care navigating these.",
                },
                "intersection_type": {
                    "authority": "Police in <strong>{dept}</strong> should prioritise enforcement at <strong>{value}</strong> junctions, given their elevated share of accidents here relative to the national norm.",
                    "commuter": "In <strong>{dept}</strong>, <strong>{value_lower}</strong> junctions are more commonly involved in accidents than the national average — stay alert approaching these.",
                },
                "location_type": {
                    "authority": "Resource allocation in <strong>{dept}</strong> should reflect its elevated share of accidents <strong>{value_lower}</strong> compared to the national norm.",
                    "commuter": "If you're travelling <strong>{value_lower}</strong> in <strong>{dept}</strong>, be aware accidents are more common in this setting here than nationally.",
                },
                "weather": {
                    "authority": "Emergency services in <strong>{dept}</strong> should maintain readiness for <strong>{value}</strong>-related incidents, which occur more often here than the national average.",
                    "commuter": "<strong>{dept}</strong> sees more <strong>{value_lower}</strong> conditions than the national average — adjust your driving accordingly if travelling through this department.",
                },
            }

            if dept_top4:
                st.markdown("**Personalized guidance based on this department's most elevated conditions**")

                for item in dept_top4:
                    feature, value, diff_pts = item["feature"], item["value"], item["diff_pts"]

                    if feature == "has_pedestrian":
                        msgs = has_pedestrian_advice(selected_dept_char, value)
                        authority_msg, commuter_msg = msgs["authority"], msgs["commuter"]
                    else:
                        templates = DEPT_FEATURE_ADVICE.get(feature)
                        if templates:
                            authority_msg = templates["authority"].format(dept=selected_dept_char, value=value, value_lower=str(value).lower())
                            commuter_msg = templates["commuter"].format(dept=selected_dept_char, value=value, value_lower=str(value).lower())
                        else:
                            continue

                    st.markdown(f"**{feature.replace('_', ' ').title()}: {value}** (+{diff_pts:.1f} pts vs national average)")

                    from utils.styling import dual_framing
                    dual_framing(
                        authority_text=authority_msg,
                        commuter_text=commuter_msg,
                    )
                    st.markdown("")
            else:
                st.caption("No notably elevated conditions found for this department.")
        else:
            st.warning(f"None of the expected feature columns were found. Available columns: {dept_df.columns.tolist()}")
    else:
        st.warning("No data available for this department.")

    st.divider()