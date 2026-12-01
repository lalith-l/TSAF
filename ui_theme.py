"""Shared beige visual theme for the Streamlit dashboard.

Presentation only — does not change forecasts, routing, or table values.
"""

import streamlit as st

INK = "#3A2E26"
MUTED = "#7A6A58"
ACCENT = "#C0562A"
FOREST = "#3F6B55"
GOLD = "#B0893A"
PAPER = "#F8F0E3"
PLOT = "#F6EBDA"
GRID = "#E4D4BC"
AXIS = "#CDBBA0"

SECTIONS = [
    "Historical Trends",
    "Source Mix",
    "Forecast & Structural Scenarios (to 2040)",
    "Resource Adequacy & Reserve Margins",
    "Date Predictor (Hourly Query Router)",
    "Demand vs Supply Response",
]

NAV_LABELS = {
    "Historical Trends": "Trends",
    "Source Mix": "Fuel Mix",
    "Forecast & Structural Scenarios (to 2040)": "Forecast · 2040",
    "Resource Adequacy & Reserve Margins": "Adequacy",
    "Date Predictor (Hourly Query Router)": "Date Predictor",
    "Demand vs Supply Response": "Demand vs Supply",
}

def logo_svg(uid: str) -> str:
    return f"""
<svg class="logo-mark" viewBox="0 0 64 64" aria-hidden="true">
  <defs>
    <linearGradient id="{uid}" x1="8" y1="4" x2="58" y2="60" gradientUnits="userSpaceOnUse">
      <stop stop-color="#E58545"/>
      <stop offset="1" stop-color="#9A3F1C"/>
    </linearGradient>
  </defs>
  <rect width="64" height="64" rx="18" fill="url(#{uid})"/>
  <circle cx="32" cy="24" r="9.5" fill="#F8F0E3"/>
  <path d="M32 8.5v4.2M46.2 18.2l-3 3M17.8 18.2l3 3M48.5 28.5h-4.2M19.7 28.5H15.5"
        stroke="#F8F0E3" stroke-width="2.2" stroke-linecap="round"/>
  <path d="M9 49c7.5 0 9-16 16.5-16S37 53 44 42s9-14 11-14"
        fill="none" stroke="#F8F0E3" stroke-width="3.4" stroke-linecap="round"/>
</svg>
"""


def inject_css():
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,560;9..144,700&family=Outfit:wght@380;500;620;720&display=swap');

html, body, [class*="css"] {
  font-family: "Outfit", "Segoe UI", sans-serif;
}

.stApp {
  background:
    radial-gradient(1200px 500px at 8% -10%, rgba(192, 86, 42, 0.10), transparent 55%),
    radial-gradient(900px 420px at 100% 0%, rgba(176, 137, 58, 0.12), transparent 50%),
    linear-gradient(180deg, #F6EBDA 0%, #EBD9BF 100%);
}

header[data-testid="stHeader"] {
  background: transparent !important;
  height: 2.6rem;
}
[data-testid="stToolbar"] { background: transparent; }
[data-testid="stSidebarNav"] { display: none; }
footer { visibility: hidden; }

.block-container {
  padding-top: 2.4rem !important;
  padding-bottom: 2rem !important;
  max-width: 1320px;
}

/* Keep the nav open in Safari. Hiding the header used to remove the only
   control that expands the sidebar, so the left panel vanished. */
section[data-testid="stSidebar"] {
  display: block !important;
  visibility: visible !important;
  transform: none !important;
  -webkit-transform: none !important;
  margin-left: 0 !important;
  left: 0 !important;
  min-width: 280px !important;
  width: 280px !important;
  position: relative !important;
  opacity: 1 !important;
}
[data-testid="stSidebar"] {
  background: #E6CBAE;
  border-right: 1px solid #C9AE86;
}
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
  display: flex !important;
  visibility: visible !important;
  opacity: 1 !important;
  z-index: 1000001 !important;
}
[data-testid="stSidebar"] > div:first-child {
  padding-top: 0.6rem !important;
  padding-bottom: 1.2rem !important;
}

.brand-block {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 12px;
  margin: 4px 4px 16px;
}
.logo-mark {
  width: 52px;
  height: 52px;
  flex: 0 0 52px;
  display: block;
  filter: drop-shadow(0 10px 16px rgba(154, 63, 28, 0.28));
}
.brand-copy .kicker {
  font-size: 10px;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: #7A4A2C;
  margin: 0 0 2px;
}
.brand-copy h1 {
  font-family: Fraunces, serif;
  font-size: 1.4rem;
  margin: 0;
  color: #2A1E18;
  font-weight: 700;
  line-height: 1.05;
}

.topbar {
  display: flex;
  align-items: center;
  gap: 14px;
  background: #FFF8EE;
  border: 1px solid #D9C7A8;
  border-radius: 16px;
  padding: 10px 16px;
  margin: 0 0 12px;
  box-shadow: 0 10px 22px rgba(90, 62, 40, 0.07);
}
.topbar .logo-mark { width: 42px; height: 42px; }
.topbar .name {
  font-family: Fraunces, serif;
  font-size: 1.45rem;
  color: #2A1E18;
  font-weight: 700;
  margin: 0;
  line-height: 1.1;
}

.side-foot {
  margin-top: 18px;
  padding: 14px 12px;
  border-top: 1px solid #C9AE86;
  color: #7A4A2C;
  font-size: 0.78rem;
  letter-spacing: 0.04em;
  line-height: 1.45;
}

[data-testid="stSidebar"] [data-testid="stRadio"] {
  padding: 0;
}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
  gap: 10px;
  display: flex;
  flex-direction: column;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  background: #FFF8EE;
  border: 1px solid #CDB48A;
  border-radius: 14px;
  padding: 14px 14px !important;
  margin: 0 !important;
  width: 100%;
  color: #2A1E18 !important;
  font-weight: 600 !important;
  font-size: 1.02rem !important;
  line-height: 1.25 !important;
  box-shadow: 0 4px 10px rgba(90, 62, 40, 0.06);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
  background: #C0562A !important;
  border-color: #9A3F1C !important;
  color: #FFF8EE !important;
  box-shadow: 0 8px 16px rgba(154, 63, 28, 0.22);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p {
  font-size: 1.02rem !important;
}

[data-testid="stMetric"] {
  background: #FFF8EE;
  border: 1px solid #D9C7A8;
  border-radius: 16px;
  padding: 12px 14px 10px;
  box-shadow: 0 10px 22px rgba(90, 62, 40, 0.06);
}
[data-testid="stMetricLabel"] { color: #7A4A2C !important; }
[data-testid="stMetricValue"] {
  font-family: Fraunces, serif !important;
  color: #2A1E18 !important;
  font-size: 1.45rem !important;
}

div[data-testid="stPlotlyChart"],
div[data-testid="stDataFrame"],
div[data-testid="stTable"] {
  background: #FFF8EE;
  border: 1px solid #D9C7A8;
  border-radius: 16px;
  padding: 8px;
  box-shadow: 0 10px 24px rgba(90, 62, 40, 0.06);
}

[data-testid="stExpander"] {
  background: #FFF8EE;
  border: 1px solid #D9C7A8;
  border-radius: 14px;
}

[data-testid="stTabs"] [data-baseweb="tab-list"] {
  background: #E8D4B8;
  border-radius: 14px;
  padding: 6px;
  gap: 8px;
  flex-wrap: wrap;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
  color: #2A1E18 !important;
  border-radius: 10px !important;
  font-size: 0.98rem !important;
  padding: 10px 16px !important;
  height: auto !important;
  white-space: nowrap !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
  background: #FFF8EE !important;
  font-weight: 650 !important;
}

.stAlert {
  border-radius: 14px !important;
  border: 1px solid #D9C7A8 !important;
}

/* Controls sit on a paper chip so they do not melt into beige */
[data-testid="stSelectbox"] > label,
[data-testid="stDateInput"] > label,
[data-testid="stRadio"] > label,
[data-testid="stSlider"] > label,
[data-testid="stNumberInput"] > label,
[data-testid="stTextInput"] > label {
  font-size: 0.72rem !important;
  letter-spacing: 0.14em !important;
  text-transform: uppercase !important;
  color: #8A3F1C !important;
  font-weight: 720 !important;
  margin-bottom: 6px !important;
}

[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stDateInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {
  background: #FFFDF8 !important;
  border: 1.6px solid #C0562A !important;
  color: #2A1E18 !important;
  min-height: 46px !important;
  border-radius: 12px !important;
  box-shadow: 0 6px 14px rgba(154, 63, 28, 0.12) !important;
  font-weight: 560 !important;
}

[data-testid="stSelectbox"] [data-baseweb="select"] svg {
  fill: #C0562A !important;
  width: 22px !important;
  height: 22px !important;
}

div[data-baseweb="popover"] {
  z-index: 10000;
}
div[data-baseweb="popover"] ul,
div[data-baseweb="menu"],
div[data-baseweb="popover"] li {
  background: #FFFDF8 !important;
  color: #2A1E18 !important;
}

[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] {
  background: #FFF8EE;
  border: 1.5px solid #C0562A;
  border-radius: 12px;
  padding: 6px 10px;
}

[data-testid="stSlider"] [data-baseweb="slider"] {
  padding-top: 8px;
}
</style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand():
    st.sidebar.markdown(
        f"""
<div class="brand-block">
  {logo_svg("aw-side")}
  <div class="brand-copy">
    <p class="kicker">India power system</p>
    <h1>Amberwatt</h1>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_foot():
    st.sidebar.markdown(
        """
<div class="side-foot">
  All-India series · 2013–2040
</div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(section: str):
    st.markdown(
        f"""
<div class="topbar">
  {logo_svg("aw-top")}
  <p class="name">Amberwatt</p>
</div>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str = ""):
    """Kept so older screens can call it; copy is no longer shown."""
    return


def style_fig(fig, height=None):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PLOT,
        font=dict(color=INK, family="Outfit, sans-serif"),
        legend=dict(
            bgcolor="rgba(255,248,238,0.92)",
            bordercolor=GRID,
            borderwidth=1,
            font=dict(color=INK),
        ),
        margin=dict(l=40, r=24, t=64, b=48),
        hoverlabel=dict(bgcolor="#FFF8EE", font_color=INK, bordercolor=AXIS),
    )
    if fig.layout.title and fig.layout.title.text:
        fig.update_layout(title_font=dict(family="Fraunces, serif", color=INK, size=16))
    if height is not None:
        fig.update_layout(height=height)
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zerolinecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zerolinecolor=GRID, tickfont=dict(color=MUTED))
    return fig


PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
