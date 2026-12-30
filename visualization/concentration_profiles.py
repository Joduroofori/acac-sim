"""Axial profiles C(z,t), q(z,t) and space-time maps."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from .theme import CONC_SCALE, SERIES, style


def _rows_at(res, times_h):
    idx = [int(np.argmin(np.abs(res.t_h - t))) for t in times_h]
    return idx


def profile_figure(res, times_h, quantity="C", q_ref=None):
    z_cm = res.z_m * 100
    fig = go.Figure()
    for i, k in enumerate(_rows_at(res, times_h)):
        if quantity == "C":
            y = res.C[k] / res.C0
        else:
            y = res.q[k] / q_ref if q_ref else res.q[k]
        fig.add_trace(go.Scatter(x=z_cm, y=y, mode="lines", name=f"t = {res.t_h[k]:.3g} h",
                                 line=dict(color=SERIES[i % len(SERIES)], width=2.5,
                                           dash="solid" if quantity == "C" else "dash")))
    fig.update_xaxes(title="Axial position from inlet z [cm]")
    if quantity == "C":
        fig.update_yaxes(title="Liquid concentration C / C₀ [–]", range=[-0.02, 1.05])
        title = "Liquid-phase concentration profiles C(z,t)"
    else:
        fig.update_yaxes(title="Adsorbed loading q / q*(C₀) [–]" if q_ref else "Adsorbed loading q [mg/g]")
        title = "Solid-phase loading profiles q(z,t)"
    return style(fig, title, 420)


def spacetime_figure(res, quantity="C", q_ref=None):
    data = res.C / res.C0 if quantity == "C" else (res.q / q_ref if q_ref else res.q)
    fig = go.Figure(go.Heatmap(x=res.t_h, y=res.z_m * 100, z=data.T, colorscale=CONC_SCALE,
                               zmin=0, zmax=1 if (quantity == "C" or q_ref) else None,
                               colorbar=dict(title="C/C₀" if quantity == "C" else "q/q*(C₀)")))
    fig.update_xaxes(title="Time [h]")
    fig.update_yaxes(title="z from inlet [cm]", autorange="reversed")
    return style(fig, "Space–time map of " + ("liquid concentration" if quantity == "C" else "adsorbed loading"), 420)
