"""Breakthrough-curve figures (Plotly)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .theme import GREY, NAVY, ORANGE, SERIES, TEAL, style


def breakthrough_figure(t_h, y, threshold=None, t_b_h=None, label="1-D transport model",
                        illustrative=True, marker_time_h=None, extra=None, title=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t_h, y=y, mode="lines", name=label, line=dict(color=NAVY, width=3)))
    if extra:
        dash = ["dash", "dot", "dashdot"]
        for i, (name, yy) in enumerate(extra.items()):
            fig.add_trace(go.Scatter(x=t_h, y=yy, mode="lines", name=name,
                                     line=dict(color=SERIES[(i + 1) % len(SERIES)], width=2, dash=dash[i % 3])))
    if threshold is not None:
        fig.add_hline(y=threshold, line=dict(color=ORANGE, dash="dash"),
                      annotation_text=f"Breakthrough criterion C/C₀ = {threshold:.2f}",
                      annotation_position="top left")
    if t_b_h is not None:
        fig.add_vline(x=t_b_h, line=dict(color=ORANGE, dash="dot"),
                      annotation_text=f"t_b = {t_b_h:.3g} h", annotation_position="bottom right")
    if marker_time_h is not None:
        yy = float(np.interp(marker_time_h, t_h, y))
        fig.add_trace(go.Scatter(x=[marker_time_h], y=[yy], mode="markers", name="Selected time",
                                 marker=dict(size=12, color=TEAL, line=dict(color=NAVY, width=2))))
    fig.update_xaxes(title="Time t [h]")
    fig.update_yaxes(title="C_out / C₀ [–]", range=[-0.02, 1.05])
    t = title or "Breakthrough curve" + (" (illustrative parameters – not calibrated)" if illustrative else "")
    return style(fig, t, 430)


def overlay_figure(curves_df, value_label, threshold=None, title=None):
    fig = go.Figure()
    for i, (v, g) in enumerate(curves_df.groupby("value", sort=True)):
        fig.add_trace(go.Scatter(x=g["time_h"], y=g["C_over_C0"], mode="lines",
                                 name=f"{value_label} = {v:g}", line=dict(color=SERIES[i % len(SERIES)], width=2.5)))
    if threshold:
        fig.add_hline(y=threshold, line=dict(color=ORANGE, dash="dash"))
    fig.update_xaxes(title="Time t [h]")
    fig.update_yaxes(title="C_out / C₀ [–]", range=[-0.02, 1.05])
    return style(fig, title or f"Breakthrough curves for different {value_label.lower()}", 450)


def experimental_fit_figure(t_min, y_exp, fits: dict, t_dense_min, title="Experimental data vs. fitted models"):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.06)
    fig.add_trace(go.Scatter(x=np.asarray(t_min) / 60, y=y_exp, mode="markers", name="Measured (uploaded data)",
                             marker=dict(color=NAVY, size=8, symbol="circle-open", line=dict(width=2))), 1, 1)
    for i, (name, (ydense, resid)) in enumerate(fits.items()):
        c = SERIES[(i + 1) % len(SERIES)]
        fig.add_trace(go.Scatter(x=np.asarray(t_dense_min) / 60, y=ydense, mode="lines", name=f"{name} (fitted)",
                                 line=dict(color=c, width=2.5)), 1, 1)
        if resid is not None:
            tr, rr = resid
            fig.add_trace(go.Scatter(x=np.asarray(tr) / 60, y=rr, mode="markers", name=f"{name} residuals",
                                     marker=dict(color=c, size=6), showlegend=False), 2, 1)
    fig.add_hline(y=0, line=dict(color=GREY, width=1), row=2, col=1)
    fig.update_yaxes(title="C/C₀ [–]", row=1, col=1)
    fig.update_yaxes(title="Residual", row=2, col=1)
    fig.update_xaxes(title="Time [h]", row=2, col=1)
    return style(fig, title, 600)


def efficiency_figure(ts, marker_time_h=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts["time_h"], y=ts["removal_eff_pct"], name="Instantaneous η(t)",
                             line=dict(color=NAVY, width=2.5)))
    fig.add_trace(go.Scatter(x=ts["time_h"], y=ts["cumulative_removal_pct"], name="Cumulative removal",
                             line=dict(color=TEAL, width=2.5, dash="dash")))
    if marker_time_h is not None:
        fig.add_vline(x=marker_time_h, line=dict(color=ORANGE, dash="dot"))
    fig.update_xaxes(title="Time [h]")
    fig.update_yaxes(title="Removal [%]", range=[-2, 102])
    return style(fig, "Instantaneous vs. cumulative removal efficiency", 380)


def uptake_figure(ts, marker_time_h=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts["time_h"], y=ts["M_ads_mg"], name="Net removal from stream M_ads",
                             line=dict(color=NAVY, width=2.5)))
    fig.add_trace(go.Scatter(x=ts["time_h"], y=ts["M_solid_mg"], name="Solid-phase inventory",
                             line=dict(color=TEAL, width=2.5, dash="dash")))
    fig.add_trace(go.Scatter(x=ts["time_h"], y=ts["M_liquid_mg"], name="Liquid hold-up in voids",
                             line=dict(color=ORANGE, width=2, dash="dot")))
    if marker_time_h is not None:
        fig.add_vline(x=marker_time_h, line=dict(color=ORANGE, dash="dot"))
    fig.update_xaxes(title="Time [h]")
    fig.update_yaxes(title="Contaminant mass [mg]")
    return style(fig, "Cumulative contaminant uptake", 380)
