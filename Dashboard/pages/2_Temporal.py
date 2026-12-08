# Temporal Patterns page (O2) - headline findings header
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import streamlit as st
from utils.styling import apply_global_style, page_header
from utils.data_loader import load_temporal_outputs

import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="Temporal Patterns", layout="wide")
apply_global_style()

page_header("Temporal Analysis", "Objective 1")

temporal_data = load_temporal_outputs()
shootout = temporal_data.get("shootout_comparison")

# --- Component 1: Headline findings header ---
st.subheader("Model Performance")

if shootout is not None:
    winner_row = shootout.loc[shootout["Rank"] == 1].iloc[0]

    col1, col2 = st.columns(2)
    col1.metric("Winning Model", winner_row["Model"])
    col2.metric("MAPE", f"{winner_row['MAPE (%)']}%")

    st.caption(
        f"The {winner_row['Model']} model achieved the lowest forecast error, "
        f"confirming daily accident counts follow a learnable, predictable pattern."
    )
else:
    st.error("Could not load shootout_comparison.csv.")

st.divider()

# --- Component 2: Raw time series ---
st.subheader("Daily Accident Counts Over Time (2005-2016)")

import pandas as pd
import plotly.express as px
from utils.data_loader import load_master_data

df_master = load_master_data()

if df_master is not None:
    date_col = None
    for candidate in ["date", "accident_date", "crash_date"]:
        if candidate in df_master.columns:
            date_col = candidate
            break

    if date_col:
        df_master[date_col] = pd.to_datetime(df_master[date_col])
        daily_counts = df_master.groupby(df_master[date_col].dt.date).size().reset_index(name="accident_count")
        daily_counts.columns = ["date", "accident_count"]

        st.caption(
            "Notice the Repeating Yearly Cycle and Gradual Trend - This is the Pattern the "
            "STL Decomposition Below Formally Separates."
        )

        fig_series = px.line(daily_counts, x="date", y="accident_count")
        fig_series.update_traces(line_color="#1D9E75")
        fig_series.update_layout(
            height=350,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis_title="",
            yaxis_title="Daily Accident Count",
        )
        st.plotly_chart(fig_series, use_container_width=True)
    elif all(c in df_master.columns for c in ["year", "month", "day"]):
        month_str = df_master["year"].astype(str) + "-" + df_master["month"].astype(str) + "-" + df_master["day"].astype(str)
        df_master["date"] = pd.to_datetime(month_str, format="%Y-%B-%d", errors="coerce")

        if df_master["date"].isna().all():
            st.warning(
                f"Could not parse dates from year/month/day columns. "
                f"Sample values - year: {df_master['year'].iloc[0]}, "
                f"month: {df_master['month'].iloc[0]}, day: {df_master['day'].iloc[0]}"
            )
        else:
            daily_counts = df_master.groupby(df_master["date"].dt.date).size().reset_index(name="accident_count")
            daily_counts.columns = ["date", "accident_count"]

            st.caption(
                "Notice the repeating yearly cycle and gradual trend - this is the pattern the "
                "STL decomposition below formally separates."
            )

            fig_series = px.line(daily_counts, x="date", y="accident_count")
            fig_series.update_traces(line_color="#1D9E75")
            fig_series.update_layout(
                height=350,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis_title="",
                yaxis_title="Daily Accident Count",
            )
            st.plotly_chart(fig_series, use_container_width=True)
    else:
        st.warning(
            f"Couldn't find a date column or year/month/day columns to build the time series. "
            f"Actual columns available: {df_master.columns.tolist()}"
        )
else:
    st.error("Could not load master dataset.")

st.divider()

# --- Component 3: STL decomposition ---
st.subheader("Decomposing the Pattern: Trend, Seasonality, and Residual")
st.caption(
    "Trend shows the long-term direction, seasonal shows the repeating yearly cycle, "
    "and residual is what's left after removing both - this is what the STL+GRU model learns to predict."
)

stl_data = temporal_data.get("stl_components")

if stl_data is not None:
    date_col_stl = None
    for candidate in ["date", "Date", "index"]:
        if candidate in stl_data.columns:
            date_col_stl = candidate
            break

    trend_col = next((c for c in stl_data.columns if "trend" in c.lower()), None)
    seasonal_col = next((c for c in stl_data.columns if "seasonal" in c.lower()), None)
    resid_col = next((c for c in stl_data.columns if "resid" in c.lower()), None)

    if date_col_stl and trend_col and seasonal_col and resid_col:
        stl_data[date_col_stl] = pd.to_datetime(stl_data[date_col_stl])

        for label, col, color in [
            ("Trend", trend_col, "#1D9E75"),
            ("Seasonal", seasonal_col, "#185FA5"),
            ("Residual", resid_col, "#D85A30"),
        ]:
            st.markdown(f"**{label}**")
            fig_component = px.line(stl_data, x=date_col_stl, y=col)
            fig_component.update_traces(line_color=color)
            fig_component.update_layout(
                height=200,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis_title="",
                yaxis_title="",
            )
            st.plotly_chart(fig_component, use_container_width=True)
    else:
        st.warning(
            f"Couldn't auto-detect date/trend/seasonal/residual columns. "
            f"Actual columns found: {stl_data.columns.tolist()}"
        )
else:
    st.error("Could not load stl_components.csv.")

st.divider()

# --- Component 4: Model shootout comparison ---
st.subheader("Model shootout: why STL+GRU won")
st.caption(
    "Three different forecasting approaches were tested on the same walk-forward test period. "
    "Select a model below to compare its predictions against actual values."
)

st.dataframe(shootout, use_container_width=True, hide_index=True)

stl_gru_pred = temporal_data.get("stl_gru_predictions")
sarima_lstm_pred = temporal_data.get("sarima_lstm_predictions")
cnn_bilstm_pred = temporal_data.get("cnn_bilstm_predictions")

if stl_gru_pred is not None and sarima_lstm_pred is not None and cnn_bilstm_pred is not None:
    model_choice = st.radio(
        "Compare model:",
        ["STL+GRU (winner)", "SARIMA+LSTM", "CNN-BiLSTM"],
        horizontal=True,
    )

    model_map = {
        "STL+GRU (winner)": (stl_gru_pred, "predicted_stl_gru", "#1D9E75"),
        "SARIMA+LSTM": (sarima_lstm_pred, "predicted_sarima_lstm", "#185FA5"),
        "CNN-BiLSTM": (cnn_bilstm_pred, "predicted_cnn_bilstm", "#D85A30"),
    }

    selected_df, pred_col, pred_color = model_map[model_choice]
    selected_df = selected_df.copy()
    selected_df["date"] = pd.to_datetime(selected_df["date"])

    fig_shootout = go.Figure()
    fig_shootout.add_trace(go.Scatter(
        x=selected_df["date"], y=selected_df["actual"],
        mode="lines", name="Actual", line=dict(color="#A9A9A9", width=2),
    ))
    fig_shootout.add_trace(go.Scatter(
        x=selected_df["date"], y=selected_df[pred_col],
        mode="lines", name=model_choice, line=dict(color=pred_color, width=2),
    ))
    fig_shootout.update_layout(
        height=400,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="",
        yaxis_title="Daily accident count",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_shootout, use_container_width=True)

    model_name_map = {
        "STL+GRU (winner)": "STL + GRU",
        "SARIMA+LSTM": "SARIMA + LSTM",
        "CNN-BiLSTM": "CNN-BiLSTM",
    }
    mape_row = shootout.loc[shootout["Model"] == model_name_map[model_choice]]
    if not mape_row.empty:
        st.caption(f"{model_choice} - MAPE: {mape_row.iloc[0]['MAPE (%)']}%")
else:
    st.warning("One or more model prediction files could not be loaded.")

st.divider()

# --- Component 5: Time period characterization ---
st.subheader("Characterize a Specific Time Period")
st.caption(
    "Select a month to see how accident volume compares to the norm, and which conditions "
    "were most elevated relative to their usual share of accidents."
)

month_order = ["January", "February", "March", "April", "May", "June",
                "July", "August", "September", "October", "November", "December"]
month_to_num = {m: i + 1 for i, m in enumerate(month_order)}

years_available = sorted(df_master["year"].unique())

pc_col1, pc_col2 = st.columns(2)
with pc_col1:
    selected_year = st.selectbox("Year", years_available, index=0)
with pc_col2:
    months_in_year = df_master.loc[df_master["year"] == selected_year, "month"].unique()
    ordered_months = [m for m in month_order if m in months_in_year]
    selected_month = st.selectbox("Month", ordered_months, index=0)

period_df = df_master[(df_master["year"] == selected_year) & (df_master["month"] == selected_month)]

if len(period_df) > 0:
    import calendar
    days_in_month = calendar.monthrange(selected_year, month_to_num[selected_month])[1]

    period_daily_avg = len(period_df) / days_in_month
    overall_daily_avg = len(df_master) / df_master["date"].dt.date.nunique()
    pct_diff = ((period_daily_avg - overall_daily_avg) / overall_daily_avg) * 100

    cc1, cc2, cc3 = st.columns(3)
    cc1.metric("Total accidents", f"{len(period_df):,}")
    cc2.metric("Avg. daily accidents", f"{period_daily_avg:.1f}")
    cc3.metric("Vs. dataset average", f"{pct_diff:+.1f}%")

    if abs(pct_diff) > 10:
        direction = "above" if pct_diff > 0 else "below"
        st.info(f"{selected_month} {selected_year} saw notably {direction}-average accident volume ({abs(pct_diff):.1f}%).")

    st.markdown("**Most Elevated Conditions vs Their Usual Share:**")

    mode_features = ["weather", "lighting", "road_surface", "has_pedestrian", "collision_type", "road_type", "time_of_day"]
    available_mode_features = [f for f in mode_features if f in period_df.columns]

    @st.cache_data
    def compute_overall_proportions(_df, features):
        return {f: _df[f].value_counts(normalize=True) for f in features}

    overall_props = compute_overall_proportions(df_master, available_mode_features)

    def render_elevation_row(features):
        cols = st.columns(len(features))
        for i, feature in enumerate(features):
            period_props = period_df[feature].value_counts(normalize=True)
            diff = (period_props - overall_props[feature]).dropna().sort_values(ascending=False)

            with cols[i]:
                st.markdown(f"**{feature.replace('_', ' ').title()}**")
                if not diff.empty and diff.iloc[0] > 0:
                    top_val = diff.index[0]
                    top_diff_pts = diff.iloc[0] * 100
                    st.caption(f"{top_val}")
                    st.caption(f":green[+{top_diff_pts:.1f} pts vs average]")
                else:
                    st.caption("No notable elevation")

    if available_mode_features:
        render_elevation_row(available_mode_features[:4])
        st.markdown("")
        render_elevation_row(available_mode_features[4:])

        st.markdown("")
        st.markdown("**Full Breakdown - Top 3 Conditions Per Factor**")

        def render_breakdown_card(feature):
            top3 = period_df[feature].value_counts(normalize=True).head(3) * 100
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

        breakdown_row1 = st.columns(4)
        for i, feature in enumerate(available_mode_features[:4]):
            with breakdown_row1[i]:
                render_breakdown_card(feature)

        st.markdown("")
        breakdown_row2 = st.columns(4)
        for i, feature in enumerate(available_mode_features[4:]):
            with breakdown_row2[i]:
                render_breakdown_card(feature)

        st.markdown("")

        # --- Find the top 4 most elevated conditions across all features ---
        elevated_candidates = []
        for feature in available_mode_features:
            period_props = period_df[feature].value_counts(normalize=True)
            diff = (period_props - overall_props[feature]).dropna().sort_values(ascending=False)
            if not diff.empty and diff.iloc[0] > 0:
                elevated_candidates.append({
                    "feature": feature,
                    "value": diff.index[0],
                    "diff_pts": diff.iloc[0] * 100,
                })

        top4 = sorted(elevated_candidates, key=lambda x: x["diff_pts"], reverse=True)[:4]

        # --- Role-specific message templates, per feature type ---
        FEATURE_ADVICE = {
            "weather": {
                "authority": "Firefighters and paramedics should prepare for weather-related incident response, and police should increase patrol vigilance during <strong>{value}</strong> conditions.",
                "commuter": "Watch out for <strong>{value_lower}</strong> conditions this period — reduce your speed and increase your following distance.",
            },
            "lighting": {
                "authority": "Police and EMS should account for reduced visibility during <strong>{value}</strong> conditions when planning patrol routes and response times.",
                "commuter": "Visibility may be reduced due to <strong>{value_lower}</strong> — use your headlights and slow down accordingly.",
            },
            "road_surface": {
                "authority": "Fire and rescue teams should anticipate longer response and extraction times linked to <strong>{value}</strong> road conditions, which increase braking distance and skid risk.",
                "commuter": "Roads may be <strong>{value_lower}</strong> this period — brake earlier and avoid sudden steering movements.",
            },
            "has_pedestrian": {
                "authority": "Police and EMS should increase pedestrian-safety patrols and prepare for pedestrian-involved incident response, given the elevated pedestrian involvement (<strong>{value}</strong>) this period.",
                "commuter": "Pedestrian involvement was more common this period (<strong>{value}</strong>) — stay alert for people crossing, especially near junctions and crossings.",
            },
            "collision_type": {
                "authority": "Police should prioritise enforcement at junctions and merge points, given the elevated share of <strong>{value}</strong> collisions this period.",
                "commuter": "<strong>{value}</strong> collisions were more common this period — pay extra attention at junctions, merges, and lane changes.",
            },
            "road_type": {
                "authority": "Patrol and response planning should account for the elevated share of accidents on <strong>{value}</strong> roads this period.",
                "commuter": "More accidents than usual occurred on <strong>{value_lower}</strong> — adjust your speed and following distance if you're travelling on this type of road.",
            },
            "time_of_day": {
                "authority": "Police, fire, and EMS should schedule heightened readiness during the <strong>{value}</strong> period, given the elevated share of accidents at this time.",
                "commuter": "Accidents were more common during the <strong>{value_lower}</strong> this period — stay extra alert if you're commuting at this time.",
            },
        }

        if top4:
            st.markdown("**Personalized Guidance Based on the Most Elevated Conditions**")

            for item in top4:
                feature, value, diff_pts = item["feature"], item["value"], item["diff_pts"]
                templates = FEATURE_ADVICE.get(feature)

                if templates:
                    authority_msg = templates["authority"].format(value=value, value_lower=str(value).lower())
                    commuter_msg = templates["commuter"].format(value=value, value_lower=str(value).lower())

                    st.markdown(f"**{feature.replace('_', ' ').title()}: {value}** (+{diff_pts:.1f} pts vs average)")

                    from utils.styling import dual_framing
                    dual_framing(
                        authority_text=authority_msg,
                        commuter_text=commuter_msg,
                    )
                    st.markdown("")
        else:
            st.caption("No notably elevated conditions found for this period.")

st.divider()

# --- Component 6: Live forward forecast ---
st.subheader("Live Forecast: What Happens Next?")
st.caption(
    "A genuine forward forecast using the trained STL+GRU model. Trend is held at its last known "
    "value and seasonal patterns are reused from one cycle prior - only the residual component is "
    "live-predicted."
)

from utils.data_loader import load_temporal_model

temporal_model_bundle = load_temporal_model()
gru_model = temporal_model_bundle.get("model")
residual_scaler = temporal_model_bundle.get("residual_scaler")

stl_data_fc = temporal_data.get("stl_components")

if gru_model is not None and residual_scaler is not None and stl_data_fc is not None:
    date_col_fc = next((c for c in stl_data_fc.columns if c.lower() in ["date", "index"]), None)
    trend_col_fc = next((c for c in stl_data_fc.columns if "trend" in c.lower()), None)
    seasonal_col_fc = next((c for c in stl_data_fc.columns if "seasonal" in c.lower()), None)
    resid_col_fc = next((c for c in stl_data_fc.columns if "resid" in c.lower()), None)

    if date_col_fc and trend_col_fc and seasonal_col_fc and resid_col_fc:
        stl_data_fc = stl_data_fc.copy()
        stl_data_fc[date_col_fc] = pd.to_datetime(stl_data_fc[date_col_fc])
        stl_data_fc = stl_data_fc.sort_values(date_col_fc).reset_index(drop=True)

        horizon = st.radio("Forecast Horizon", [7, 14, 30], horizontal=True)

        if st.button("Generate Live Forecast"):
            LOOKBACK = 21

            last_date = stl_data_fc[date_col_fc].max()
            last_residuals = stl_data_fc[resid_col_fc].values[-LOOKBACK:]
            last_trend = stl_data_fc[trend_col_fc].values[-1]

            scaled_seq = residual_scaler.transform(last_residuals.reshape(-1, 1)).flatten().tolist()

            def get_seasonal_for_date(target_date):
                lookup_date = target_date - pd.Timedelta(days=365)
                closest_idx = (stl_data_fc[date_col_fc] - lookup_date).abs().idxmin()
                return stl_data_fc.loc[closest_idx, seasonal_col_fc]

            forecast_dates, forecast_values = [], []

            with st.spinner("Running live inference..."):
                for step in range(horizon):
                    input_seq = np.array(scaled_seq[-LOOKBACK:]).reshape(1, LOOKBACK, 1)
                    pred_scaled = gru_model.predict(input_seq, verbose=0)[0][0]
                    scaled_seq.append(pred_scaled)

                    pred_residual = residual_scaler.inverse_transform([[pred_scaled]])[0][0]
                    forecast_date = last_date + pd.Timedelta(days=step + 1)
                    seasonal_val = get_seasonal_for_date(forecast_date)

                    forecast_value = last_trend + seasonal_val + pred_residual
                    forecast_dates.append(forecast_date)
                    forecast_values.append(max(0, forecast_value))

            forecast_df = pd.DataFrame({"date": forecast_dates, "forecast": forecast_values})

            historical_tail = stl_data_fc.tail(60).copy()
            historical_tail["actual_reconstructed"] = (
                historical_tail[trend_col_fc] + historical_tail[seasonal_col_fc] + historical_tail[resid_col_fc]
            )

            fig_forecast = go.Figure()
            fig_forecast.add_trace(go.Scatter(
                x=historical_tail[date_col_fc], y=historical_tail["actual_reconstructed"],
                mode="lines", name="Recent history", line=dict(color="#2C2C2A", width=2),
            ))
            fig_forecast.add_trace(go.Scatter(
                x=forecast_df["date"], y=forecast_df["forecast"],
                mode="lines+markers", name="Live forecast", line=dict(color="#D85A30", width=2, dash="dash"),
            ))
            fig_forecast.update_layout(
                height=400,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis_title="",
                yaxis_title="Daily accident count",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(fig_forecast, use_container_width=True)

            avg_forecast = forecast_df["forecast"].mean()
            st.caption(f"Average forecasted daily accidents over the next {horizon} days: {avg_forecast:.0f}")

            # --- Component 7: Dual framing (tied to the live forecast, unique per horizon) ---
            first_half_avg = forecast_df["forecast"].iloc[:len(forecast_df)//2].mean()
            second_half_avg = forecast_df["forecast"].iloc[len(forecast_df)//2:].mean()
            trend_direction = "rising" if second_half_avg > first_half_avg else "falling" if second_half_avg < first_half_avg else "stable"

            from utils.styling import dual_framing

            HORIZON_FRAMING = {
                7: {
                    "authority": (
                        "This 7-day projection is short enough to support immediate operational decisions — "
                        "daily patrol allocation, shift staffing, and emergency response readiness for the coming week. "
                        "The model projects an average of <strong>{avg:.0f} accidents/day</strong>, with a "
                        "<strong>{trend}</strong> trend across the period."
                    ),
                    "commuter": (
                        "Over the next <strong>7 days</strong>, accident risk is projected to stay <strong>{trend}</strong>, "
                        "averaging around <strong>{avg:.0f} accidents/day</strong> nationally. This short window offers "
                        "the most reliable near-term picture — a useful check before your commute this week."
                    ),
                },
                14: {
                    "authority": (
                        "This 14-day projection supports slightly longer-range planning — two-week staffing schedules "
                        "and resourcing decisions can be adjusted in line with the projected average of "
                        "<strong>{avg:.0f} accidents/day</strong> and its <strong>{trend}</strong> trend."
                    ),
                    "commuter": (
                        "Over the next <strong>2 weeks</strong>, accident risk is projected to stay <strong>{trend}</strong>, "
                        "averaging around <strong>{avg:.0f} accidents/day</strong> nationally. Keep this in mind if you have "
                        "regular trips planned over the coming fortnight."
                    ),
                },
                30: {
                    "authority": (
                        "This 30-day projection is best used for broader monthly resource planning rather than day-to-day "
                        "decisions, given the wider forecast window. The projected average of "
                        "<strong>{avg:.0f} accidents/day</strong> and its <strong>{trend}</strong> trend can inform "
                        "monthly staffing and enforcement priorities, though shorter horizons should be checked closer to the date "
                        "for more reliable day-level accuracy."
                    ),
                    "commuter": (
                        "Looking a full <strong>month</strong> ahead, accident risk is projected to stay <strong>{trend}</strong>, "
                        "averaging around <strong>{avg:.0f} accidents/day</strong> nationally. Treat this as a general seasonal "
                        "outlook rather than a precise day-to-day guide, since forecast accuracy naturally decreases the further out it looks."
                    ),
                },
            }

            framing = HORIZON_FRAMING[horizon]

            dual_framing(
                authority_text=framing["authority"].format(avg=avg_forecast, trend=trend_direction),
                commuter_text=framing["commuter"].format(avg=avg_forecast, trend=trend_direction),
            )