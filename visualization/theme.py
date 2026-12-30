"""Shared visual identity: a modern, light palette (deep ink, teal, warm amber)."""
INK = "#10243E"
NAVY = INK                      # kept for backwards compatibility with older modules
TEAL = "#0E8A94"
TEAL_LIGHT = "#8FD3D8"
ORANGE = "#F2994A"
AMBER = "#F5B041"
RED = "#E5484D"
GREEN = "#2FA66B"
GREY = "#6B7A90"
LIGHT = "#F5F8FB"
SERIES = ["#10243E", "#0E8A94", "#F2994A", "#7B6CD9", "#E5484D", "#2FA66B", "#8A97A8"]

# low -> high concentration: pale blue -> teal -> orange -> red
CONC_SCALE = [[0.0, "#EAF6FB"], [0.15, "#BFE3F0"], [0.4, TEAL], [0.7, ORANGE], [1.0, RED]]
# carbon fullness: fresh (pale sand) -> full (deep amber/brown)
FULL_SCALE = [[0.0, "#EEF6F4"], [0.35, "#BFE3D9"], [0.7, "#F5B041"], [1.0, "#B4531A"]]

LAYOUT = dict(template="plotly_white",
              font=dict(family="Inter, 'Segoe UI', system-ui, Arial", size=13, color=INK),
              margin=dict(l=60, r=24, t=56, b=50), colorway=SERIES,
              legend=dict(bgcolor="rgba(255,255,255,0.85)"),
              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")

APP_CSS = f"""
<style>
html, body, [class*="css"] {{font-family: Inter, 'Segoe UI', system-ui, -apple-system, Arial, sans-serif;}}
.block-container {{padding-top: 1.4rem; max-width: 1280px;}}
h1, h2, h3, h4 {{color: {INK}; letter-spacing: -0.01em;}}
[data-testid="stSidebar"] {{background: linear-gradient(180deg, #F2F7FA 0%, #E9F2F5 100%);}}
[data-testid="stMetricValue"] {{font-size: 1.35rem; color: {INK};}}
.stButton > button, .stDownloadButton > button {{border-radius: 10px; font-weight: 600;}}
.stButton > button[kind="primary"] {{background: {TEAL}; border: none;}}
.stButton > button[kind="primary"]:hover {{background: #0B737C;}}

/* hero */
.hero {{background: linear-gradient(120deg, {INK} 0%, #0D5C6B 55%, {TEAL} 100%); color: #fff;
  padding: 26px 30px; border-radius: 18px; margin-bottom: 14px; box-shadow: 0 8px 24px rgba(16,36,62,.18);}}
.hero h1 {{color: #fff; margin: 0 0 4px 0; font-size: 2rem;}}
.hero p {{margin: 0; opacity: .92; font-size: 1.05rem; max-width: 760px;}}
.acac-banner {{background: linear-gradient(90deg, {INK} 0%, {TEAL} 100%); color: white; padding: 14px 20px;
  border-radius: 12px; margin-bottom: 12px;}}
.acac-banner h1 {{color: white; margin: 0; font-size: 1.6rem;}} .acac-banner p {{margin: 0; opacity: .9;}}

/* stepper */
.stepper {{display:flex; gap:8px; flex-wrap:wrap; margin: 4px 0 18px 0;}}
.step {{flex:1; min-width: 120px; padding: 10px 12px; border-radius: 12px; background:#EEF3F7; color:{GREY};
  font-size:.86rem; font-weight:600; border:1px solid #E1E9F0;}}
.step b {{display:inline-block; width:22px; height:22px; line-height:22px; text-align:center; border-radius:50%;
  background:#D5DFE8; color:{INK}; margin-right:7px; font-size:.78rem;}}
.step.done {{background:#E3F4EC; color:#1E7A50; border-color:#C7E9D8;}} .step.done b {{background:{GREEN}; color:#fff;}}
.step.now {{background:#fff; color:{INK}; border-color:{TEAL}; box-shadow:0 2px 10px rgba(14,138,148,.18);}}
.step.now b {{background:{TEAL}; color:#fff;}}

/* cards */
.card {{background:#fff; border:1px solid #E3EAF1; border-radius:16px; padding:18px 20px; margin-bottom:12px;
  box-shadow: 0 2px 10px rgba(16,36,62,.05);}}
.card h4 {{margin:0 0 6px 0;}}
.kpi {{background:#fff; border:1px solid #E3EAF1; border-radius:16px; padding:16px 18px; height:100%;
  box-shadow: 0 2px 10px rgba(16,36,62,.05);}}
.kpi .lab {{color:{GREY}; font-size:.82rem; font-weight:600; text-transform:uppercase; letter-spacing:.04em;}}
.kpi .val {{color:{INK}; font-size:1.7rem; font-weight:750; line-height:1.15; white-space:nowrap; margin:4px 0;}}
.kpi .sub {{color:{GREY}; font-size:.88rem;}}
.kpi.good {{border-top: 4px solid {GREEN};}} .kpi.teal {{border-top: 4px solid {TEAL};}}
.kpi.amber {{border-top: 4px solid {AMBER};}} .kpi.ink {{border-top: 4px solid {INK};}}
.story {{font-size:1.08rem; line-height:1.65; background:#F3FAF8; border:1px solid #D4EEE6; border-radius:14px;
  padding:16px 20px; color:{INK};}}
.chip {{display:inline-block; padding:4px 11px; border-radius:20px; font-size:.84rem; font-weight:600; margin:2px 6px 2px 0;}}
.chip.good {{background:#E3F4EC; color:#1E7A50;}} .chip.warn {{background:#FFF1DA; color:#9A5B0B;}}
.chip.bad {{background:#FDE7E8; color:#B4262B;}} .chip.info {{background:#E8EFF8; color:#2C4A73;}}
.note {{border-left:4px solid {TEAL}; background:#F3F8FA; padding:10px 14px; border-radius:8px; margin:8px 0;
  color:{INK};}}
.note.warn {{border-color:{AMBER}; background:#FFF8EA;}} .note.bad {{border-color:{RED}; background:#FDF0F0;}}
.note.good {{border-color:{GREEN}; background:#F0FAF5;}}
.tag {{display:inline-block; padding:1px 8px; border-radius:10px; font-size:0.75rem; margin-right:4px;}}
.tag-assumed {{background:#FDECDC; color:#8A4B12;}} .tag-calculated {{background:#DCEFF0; color:#0B5E60;}}
.tag-fitted {{background:#E6E0F3; color:#4B3A7A;}} .tag-measured {{background:#DDEBDD; color:#245C24;}}
.tag-user {{background:#E8EDF5; color:{INK};}}
.pipe {{display:flex; align-items:center; gap:10px; flex-wrap:wrap; margin:4px 0 2px 0;}}
.pipe div {{background:#fff; border:1px solid #E3EAF1; border-radius:12px; padding:8px 12px; font-size:.9rem;}}
</style>
"""


def style(fig, title=None, height=None):
    fig.update_layout(**LAYOUT)
    fig.update_xaxes(gridcolor="#E6EDF3", zeroline=False)
    fig.update_yaxes(gridcolor="#E6EDF3", zeroline=False)
    if title:
        fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=16)))
    if height:
        fig.update_layout(height=height)
    return fig
