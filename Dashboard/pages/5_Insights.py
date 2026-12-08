# 5_Insights.py
# Actionable Insights page (O1, flagship)
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import streamlit as st
from utils.styling import apply_global_style, page_header
from utils.data_loader import load_temporal_outputs, load_spatial_outputs, load_o3_outputs

st.set_page_config(page_title="Actionable Insights", page_icon="bulb", layout="wide")
apply_global_style()

page_header(
    "Actionable Insights",
    "Objective 3"
)

temporal_data = load_temporal_outputs()
spatial_data = load_spatial_outputs()
o3_data = load_o3_outputs()

# --- Component 1: Cross-Track Synthesis Header ---
st.subheader("Three Tracks, One Picture")
st.caption(
    "Each analysis track examined crash risk from a different angle - when, where, and why. "
    "Together, they form a complete evidence base for the insights below."
)

temporal_shootout = temporal_data.get("shootout_comparison")
spatial_shootout = spatial_data.get("shootout_comparison")
o3_perf = o3_data.get("findings_summary", {}).get("Model Performance", {})

tcol1, tcol2, tcol3 = st.columns(3)

with tcol1:
    st.markdown("**Temporal - When**")
    if temporal_shootout is not None and "Rank" in temporal_shootout.columns:
        t_winner = temporal_shootout.loc[temporal_shootout["Rank"] == 1].iloc[0]
        st.metric(t_winner["Model"], f"{t_winner['MAPE (%)']}% MAPE")
        st.caption("Daily accident counts follow a learnable, predictable seasonal rhythm.")
    else:
        st.warning("Temporal shootout data not available.")

with tcol2:
    st.markdown("**Spatial - Where**")
    if spatial_shootout is not None and "Rank" in spatial_shootout.columns:
        s_winner = spatial_shootout.loc[spatial_shootout["Rank"] == 1].iloc[0]
        st.metric(s_winner["Model"], f"{s_winner['MAPE (%)']}% MAPE")
        st.caption("Accident risk clusters geographically - confirmed by Moran's I (0.36, p=0.002).")
    else:
        st.warning("Spatial shootout data not available.")

with tcol3:
    st.markdown("**Combined Factors - Why**")
    if o3_perf:
        st.metric(o3_perf.get("Overall Accuracy", "N/A"), f"Macro-F1: {o3_perf.get('Macro F1-Score', 'N/A')}")
        st.caption("Urban location, road type, and traffic flow drive crash severity most.")
    else:
        st.warning("O3 findings summary not available.")

st.markdown(
    "Together, these three tracks answer three different questions about the same underlying "
    "risk: **when** accidents are most likely, **where** they cluster, and **why** certain "
    "combinations of conditions make outcomes more severe. No single track alone gives the "
    "full picture - it's the combination that turns raw data into something authorities and "
    "commuters can actually act on."
)

st.divider()

# --- Component 2: Combined Risk Factor Inventory ---
st.subheader("What Actually Drives Risk: A Cross-Track View")
st.caption(
    "Each track surfaces risk in a different form - a repeating pattern, a geographic tendency, "
    "or a combination of factors that together elevate severity. Brought together, they form a "
    "fuller picture than any single track alone."
)

risk_inventory = [
    {
        "Pattern": "Weekly & seasonal accident rhythm",
        "Track": "Temporal",
        "In Plain Terms": "Accidents rise and fall in a repeating weekly cycle, with a gradual seasonal drift across the year - predictable enough to forecast to within ~7% average error.",
    },
    {
        "Pattern": "High-risk departments cluster together",
        "Track": "Spatial",
        "In Plain Terms": "Departments with high accident counts (e.g. Paris) tend to sit next to other high-count departments, rather than being scattered randomly across the country.",
    },
    {
        "Pattern": "Low-risk departments cluster together",
        "Track": "Spatial",
        "In Plain Terms": "The same pattern holds in reverse - low-accident departments tend to neighbor other low-accident departments, not high-risk ones.",
    },
    {
        "Pattern": "A department's own history predicts its risk",
        "Track": "Spatial",
        "In Plain Terms": "A department's accident count last year is a stronger predictor of this year's count than its neighbors' levels - risk tends to persist locally over time.",
    },
    {
        "Pattern": "Urban areas + communal way roads, together",
        "Track": "Combined Factors",
        "In Plain Terms": "The strongest combined-risk pairing found - severity risk is highest when these two conditions occur at the same time, more than either alone.",
    },
    {
        "Pattern": "Urban areas + two-way traffic, together",
        "Track": "Combined Factors",
        "In Plain Terms": "Second-strongest pairing - urban crashes on two-way roads carry elevated combined risk.",
    },
    {
        "Pattern": "Side-on collisions + more people involved, together",
        "Track": "Combined Factors",
        "In Plain Terms": "Third-strongest pairing - side-on crashes become notably riskier as the number of people involved increases.",
    },
    {
        "Pattern": "Urban areas + departmental roads, together",
        "Track": "Combined Factors",
        "In Plain Terms": "Fourth-strongest pairing - a variation on the urban-road theme, specific to departmental roads.",
    },
    {
        "Pattern": "More people involved + no pedestrian present, together",
        "Track": "Combined Factors",
        "In Plain Terms": "Fifth-strongest pairing - crashes with more people involved carry elevated risk even without pedestrian involvement.",
    },
]

TRACK_COLORS = {
    "Temporal": "#1D9E75",
    "Spatial": "#185FA5",
    "Combined Factors": "#D85A30",
}

rows_html = ""
for row in risk_inventory:
    track_color = TRACK_COLORS.get(row["Track"], "#2C2C2A")
    rows_html += (
        '<div style="display: flex; border-bottom: 1px solid #EDEBE3; padding: 12px 0;">'
        f'<div style="flex: 0 0 22%; padding-right: 12px; font-weight: 600; color: #2C2C2A; white-space: normal; word-wrap: break-word;">{row["Pattern"]}</div>'
        f'<div style="flex: 0 0 14%; padding-right: 12px; color: {track_color}; font-weight: 600; white-space: normal;">{row["Track"]}</div>'
        f'<div style="flex: 1; color: #55534C; white-space: normal; word-wrap: break-word;">{row["In Plain Terms"]}</div>'
        '</div>'
    )

table_html = (
    '<div style="border: 1px solid #D3D1C7; border-radius: 8px; padding: 4px 16px;">'
    '<div style="display: flex; border-bottom: 2px solid #D3D1C7; padding: 10px 0; font-weight: 700; color: #2C2C2A;">'
    '<div style="flex: 0 0 22%; padding-right: 12px;">Pattern</div>'
    '<div style="flex: 0 0 14%; padding-right: 12px;">Track</div>'
    '<div style="flex: 1;">In Plain Terms</div>'
    '</div>'
    f'{rows_html}'
    '</div>'
)

st.markdown(table_html, unsafe_allow_html=True)

st.divider()

# --- Component 4: Authority Action Plan ---
st.subheader("Authority Action Plan")
st.caption(
    "Prioritized recommendations for road safety authorities, each grounded in evidence from "
    "one or more analysis tracks rather than general assumptions."
)

authority_actions = [
    {
        "priority": "High",
        "title": "Prioritize enforcement on urban communal-way and departmental roads with two-way traffic",
        "tracks": ["Spatial", "Combined Factors"],
        "text": (
            "These specific conditions - urban location, communal way and departmental roads, "
            "two-way traffic flow - are the strongest individual and combined predictors of severe "
            "crash outcomes nationally, and independently dominate the accident profiles of specific "
            "departments. Concentrating patrol presence, signage, and infrastructure review on roads "
            "matching this profile targets the conditions most consistently linked to severity."
        ),
    },
    {
        "priority": "High",
        "title": "Prioritize pedestrian-safety measures and highway/rural corridor interventions to reduce fatal outcomes",
        "tracks": ["Combined Factors"],
        "text": (
            "Fatal-severity outcomes are specifically driven by pedestrian involvement and "
            "rural/highway locations, with head-on collisions further elevating risk. This is a "
            "distinct pattern from general severity drivers - fatal-outcome prevention needs its own "
            "targeted focus on pedestrian infrastructure and rural/highway corridors, rather than "
            "relying on the same interventions used for reducing severity broadly."
        ),
    },
    {
        "priority": "Medium",
        "title": "Plan resourcing around the predictable weekly and seasonal accident rhythm",
        "tracks": ["Temporal"],
        "text": (
            "Accident counts follow a learnable, repeating weekly cycle with seasonal drift, "
            "forecastable to within ~7% average error. Patrol staffing, emergency response capacity, "
            "and public awareness campaigns can be scheduled in line with this predictable pattern "
            "rather than allocated uniformly across the year."
        ),
    },
]

PRIORITY_COLORS = {
    "High": "#D85A30",
    "Medium": "#E0A030",
    "Low": "#8A8875",
}

TRACK_COLORS = {
    "Temporal": "#1D9E75",
    "Spatial": "#185FA5",
    "Combined Factors": "#D85A30",
}

for item in authority_actions:
    priority_color = PRIORITY_COLORS.get(item["priority"], "#2C2C2A")
    priority_badge = (
        f'<span style="background-color: {priority_color}20; color: {priority_color}; '
        f'padding: 2px 10px; border-radius: 12px; font-size: 12px; font-weight: 700; '
        f'margin-right: 8px;">{item["priority"].upper()} PRIORITY</span>'
    )
    track_badges = "".join(
        f'<span style="background-color: {TRACK_COLORS.get(t, "#2C2C2A")}20; '
        f'color: {TRACK_COLORS.get(t, "#2C2C2A")}; padding: 2px 10px; border-radius: 12px; '
        f'font-size: 12px; font-weight: 600; margin-right: 6px;">{t}</span>'
        for t in item["tracks"]
    )
    card_html = (
        '<div style="border: 1px solid #D3D1C7; border-radius: 8px; padding: 16px; margin-bottom: 14px;">'
        f'<div style="margin-bottom: 8px;">{priority_badge}{track_badges}</div>'
        f'<div style="font-weight: 700; font-size: 16px; color: #2C2C2A; margin-bottom: 6px;">{item["title"]}</div>'
        f'<div style="color: #55534C; line-height: 1.5;">{item["text"]}</div>'
        '</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)

st.divider()

# --- Component 5: Commuter Awareness Guide ---
st.subheader("Commuter Awareness Guide")
st.caption(
    "Prioritized awareness points for everyday drivers, each grounded in the same evidence "
    "behind the authority recommendations above - reframed for personal driving decisions."
)

commuter_awareness = [
    {
        "priority": "High",
        "title": "Be extra cautious on urban communal-way and departmental roads with two-way traffic",
        "tracks": ["Spatial", "Combined Factors"],
        "text": (
            "These are the specific road conditions most strongly linked to more severe crash "
            "outcomes nationally. If your regular route includes urban communal-way or departmental "
            "roads with two-way traffic, treat these stretches with extra care - reduced speed, "
            "increased following distance, and heightened attention at junctions."
        ),
    },
    {
        "priority": "High",
        "title": "Stay alert for pedestrians, and take extra care on rural or highway roads",
        "tracks": ["Combined Factors"],
        "text": (
            "The most severe (fatal) outcomes are specifically linked to pedestrian involvement and "
            "rural/highway driving, with head-on collisions further elevating risk. Watch for "
            "pedestrians even in areas where you might not expect them, and be especially cautious "
            "overtaking or driving on rural and highway roads where head-on collision risk is higher."
        ),
    },
    {
        "priority": "Medium",
        "title": "Expect elevated accident risk during certain times of year",
        "tracks": ["Temporal"],
        "text": (
            "Accident counts follow a predictable weekly and seasonal rhythm rather than occurring "
            "randomly. Being aware that certain periods carry consistently higher accident risk than "
            "others is a simple way to raise your own alertness during those windows, rather than "
            "driving with the same level of caution year-round."
        ),
    },
]

PRIORITY_COLORS = {
    "High": "#D85A30",
    "Medium": "#E0A030",
    "Low": "#8A8875",
}

TRACK_COLORS = {
    "Temporal": "#1D9E75",
    "Spatial": "#185FA5",
    "Combined Factors": "#D85A30",
}

for item in commuter_awareness:
    priority_color = PRIORITY_COLORS.get(item["priority"], "#2C2C2A")
    priority_badge = (
        f'<span style="background-color: {priority_color}20; color: {priority_color}; '
        f'padding: 2px 10px; border-radius: 12px; font-size: 12px; font-weight: 700; '
        f'margin-right: 8px;">{item["priority"].upper()} PRIORITY</span>'
    )
    track_badges = "".join(
        f'<span style="background-color: {TRACK_COLORS.get(t, "#2C2C2A")}20; '
        f'color: {TRACK_COLORS.get(t, "#2C2C2A")}; padding: 2px 10px; border-radius: 12px; '
        f'font-size: 12px; font-weight: 600; margin-right: 6px;">{t}</span>'
        for t in item["tracks"]
    )
    card_html = (
        '<div style="border: 1px solid #D3D1C7; border-radius: 8px; padding: 16px; margin-bottom: 14px;">'
        f'<div style="margin-bottom: 8px;">{priority_badge}{track_badges}</div>'
        f'<div style="font-weight: 700; font-size: 16px; color: #2C2C2A; margin-bottom: 6px;">{item["title"]}</div>'
        f'<div style="color: #55534C; line-height: 1.5;">{item["text"]}</div>'
        '</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)

st.divider()