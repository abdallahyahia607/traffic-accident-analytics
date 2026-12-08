# This is the main entry point of the dashboard - it becomes the Overview page
import streamlit as st
from utils.styling import apply_global_style, page_header, dual_framing
from utils.data_loader import load_master_data, get_overview_stats

st.set_page_config(
    page_title="RTA Risk Dashboard",
    layout="wide"
)

apply_global_style()

page_header(
    "Road Traffic Accident Analysis Dashboard",
    "Assessing Crash Risk Factors to Support Authorities and Raise Commuter Awareness"
)

# --- Key numbers ---
st.subheader("Dataset at a Glance")

df = load_master_data()

if df is not None:
    stats = get_overview_stats(df)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{stats['total_records']:,}")

    if "year_range" in stats:
        col2.metric("Date Range", f"{stats['year_range'][0]}–{stats['year_range'][1]}")
    else:
        col2.metric("Date range", "N/A")

    if "department_count" in stats:
        col3.metric("Departments Covered", stats["department_count"])
    else:
        col3.metric("Departments covered", "N/A")

    if "severity_split" in stats:
        fatal_pct = stats["severity_split"].get("Fatal", "N/A")
        col4.metric("Fatal Accidents", f"{fatal_pct}%")
    else:
        col4.metric("Fatal accidents", "N/A")

    if stats["_missing_columns"]:
        st.warning(
            f"Some stats couldn't be computed - these columns weren't found: "
            f"{', '.join(stats['_missing_columns'])}. Actual columns in your data: "
            f"{df.columns.tolist()}"
        )
else:
    st.error("Could not load dataset.")

st.divider()

# --- Navigation teaser cards ---
st.subheader("Explore the Analysis")

nav_col1, nav_col2, nav_col3, nav_col4 = st.columns(4)

with nav_col1:
    st.markdown("**Temporal Patterns**")
    st.caption("STL+GRU forecasts daily accidents with 6.89% error - strong seasonal rhythm.")

with nav_col2:
    st.markdown("**Spatial Patterns**")
    st.caption("Significant spatial clustering confirmed (Moran's I = 0.36) across departments.")

with nav_col3:
    st.markdown("**Combined Factors**")
    st.caption("Urban location type is the strongest single driver of crash severity.")

with nav_col4:
    st.markdown("**Actionable Insights**")
    st.caption("Synthesized recommendations for authorities and commuters.")