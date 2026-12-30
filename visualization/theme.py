"""Shared visual identity: navy / teal / neutral palette."""
NAVY = "#1B2A4A"
TEAL = "#0F8B8D"
TEAL_LIGHT = "#7CC6C7"
ORANGE = "#E07A2F"
RED = "#C0392B"
GREY = "#6B7280"
LIGHT = "#F4F6F8"
SERIES = ["#1B2A4A", "#0F8B8D", "#E07A2F", "#7B5EA7", "#C0392B", "#4C9F38", "#8C8C8C"]

# low -> high concentration: pale blue -> teal -> orange -> red
CONC_SCALE = [[0.0, "#EAF4FB"], [0.15, "#BFE0F0"], [0.4, TEAL], [0.7, ORANGE], [1.0, RED]]

LAYOUT = dict(template="plotly_white", font=dict(family="Inter, Segoe UI, Arial", size=13, color=NAVY),
              margin=dict(l=60, r=20, t=50, b=50), colorway=SERIES,
              legend=dict(bgcolor="rgba(255,255,255,0.8)"))


def style(fig, title=None, height=None):
    fig.update_layout(**LAYOUT)
    if title:
        fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=16)))
    if height:
        fig.update_layout(height=height)
    return fig
