# This file holds all shared visual design choices - colors, fonts, layout
# so every dashboard page looks consistent

import streamlit as st

# Color palette: general charts, plus distinct colors for Authority vs Commuter framing
COLORS = {
    "primary": "#1D9E75",       # teal - general/neutral charts
    "authority": "#185FA5",     # blue - authority-facing insights
    "commuter": "#D85A30",      # coral - commuter-facing insights
    "background": "#FFFFFF",
    "text": "#2C2C2A",
    "text_secondary": "#5F5E5A",
    "border": "#D3D1C7",
}

# Font sizes for consistent headings across pages
FONT = {
    "page_title": "28px",
    "section_header": "20px",
    "body": "16px",
}


def apply_global_style():
    """Injects shared CSS so every page has the same look and feel."""
    st.markdown(
        f"""
        <style>
        .block-container {{
            padding-top: 2rem;
        }}
        h1 {{
            font-size: {FONT['page_title']} !important;
            color: {COLORS['text']};
        }}
        h2 {{
            font-size: {FONT['section_header']} !important;
            color: {COLORS['text']};
        }}
        .authority-box {{
            background-color: rgba(24, 95, 165, 0.08);
            border-left: 4px solid {COLORS['authority']};
            padding: 12px 16px;
            border-radius: 6px;
            margin-bottom: 8px;
        }}
        .commuter-box {{
            background-color: rgba(216, 90, 48, 0.08);
            border-left: 4px solid {COLORS['commuter']};
            padding: 12px 16px;
            border-radius: 6px;
            margin-bottom: 8px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str = ""):
    """Reusable page header so every page displays its title the same way."""
    st.title(title)
    if subtitle:
        st.markdown(
            f"<p style='color:{COLORS['text_secondary']}; font-size:16px;'>{subtitle}</p>",
            unsafe_allow_html=True,
        )
    st.divider()


def dual_framing(authority_text: str, commuter_text: str):
    """Reusable Authority/Commuter callout - used on Pages 2, 3, 4, 5."""
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""<div class="authority-box">
            <strong>For authorities:</strong><br>{authority_text}
            </div>""",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""<div class="commuter-box">
            <strong>For commuters:</strong><br>{commuter_text}
            </div>""",
            unsafe_allow_html=True,
        )