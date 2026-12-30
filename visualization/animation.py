"""Synchronised animation: column colour map + axial profiles + breakthrough curve.

All three panels are driven by the same Plotly animation frames, so the time
slider, Play, Pause and Reset buttons keep them synchronised.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .column_diagram import column_annotations, column_shapes, column_traces, heights
from .theme import NAVY, ORANGE, TEAL, style


def animated_column(res, H_cm, q_ref, downward=True, n_frames=60, frame_ms=120):
    z_cm = res.z_m * 100
    hh = heights(z_cm, H_cm, downward)
    idx = np.unique(np.linspace(0, len(res.t_s) - 1, n_frames).astype(int))
    y_bt = res.C_out / res.C0

    def dyn(k):
        prof = res.C[k] / res.C0
        ct = column_traces(z_cm, prof, H_cm, downward, colorbar_x=1.02)
        cp = go.Scatter(x=prof, y=hh, mode="lines", name="C/C₀ (liquid)", line=dict(color=NAVY, width=3))
        qp = go.Scatter(x=res.q[k] / q_ref, y=hh, mode="lines", name="q/q*(C₀) (adsorbed)",
                        line=dict(color=TEAL, width=3, dash="dash"))
        mk = go.Scatter(x=[res.t_h[k]], y=[y_bt[k]], mode="markers+text", name="Current time",
                        text=[f" t = {res.t_h[k]:.3g} h"], textposition="middle right",
                        marker=dict(size=13, color=ORANGE, line=dict(color=NAVY, width=2)))
        return ct + [cp, qp, mk]

    fig = make_subplots(rows=1, cols=3, column_widths=[0.2, 0.3, 0.5], horizontal_spacing=0.08,
                        subplot_titles=("Column (colour = C/C₀)", "Axial profiles", "Outlet breakthrough"))
    first = dyn(idx[0])
    for tr in first[:4]:
        fig.add_trace(tr, 1, 1)
    fig.add_trace(first[4], 1, 2)
    fig.add_trace(first[5], 1, 2)
    fig.add_trace(go.Scatter(x=res.t_h, y=y_bt, mode="lines", name="C_out/C₀", line=dict(color=NAVY, width=2.5)),
                  1, 3)
    fig.add_trace(first[6], 1, 3)
    dyn_idx = [0, 1, 2, 3, 4, 5, 7]

    frames = []
    for k in idx:
        d = dyn(k)
        frames.append(go.Frame(data=d, traces=dyn_idx, name=f"{k}"))
    fig.frames = frames

    for s in column_shapes(H_cm, downward, "x", "y"):
        fig.add_shape(s)
    for a in column_annotations(H_cm, downward, "x", "y"):
        fig.add_annotation(a)
    fig.update_xaxes(visible=False, range=[-0.15, 1.05], row=1, col=1)
    yr = [-0.35 * H_cm, 1.35 * H_cm]
    fig.update_yaxes(range=yr, title="Height [cm]", row=1, col=1)
    fig.update_yaxes(range=yr, row=1, col=2)
    fig.update_xaxes(range=[-0.02, 1.05], title="Normalised value [–]", row=1, col=2)
    fig.update_xaxes(title="Time [h]", row=1, col=3)
    fig.update_yaxes(title="C_out/C₀", range=[-0.02, 1.05], row=1, col=3)

    def play(ms):
        return [None, dict(frame=dict(duration=ms, redraw=True), fromcurrent=True,
                           transition=dict(duration=0), mode="immediate")]

    fig.update_layout(
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=-0.12, xanchor="left", showactive=False,
                          buttons=[dict(label="▶ Start", method="animate", args=play(frame_ms)),
                                   dict(label="⏸ Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False),
                                                           mode="immediate", transition=dict(duration=0))]),
                                   dict(label="⏮ Reset", method="animate",
                                        args=[[f"{idx[0]}"], dict(frame=dict(duration=0, redraw=True),
                                                                  mode="immediate")]),
                                   dict(label="½× speed", method="animate", args=play(frame_ms * 2)),
                                   dict(label="2× speed", method="animate", args=play(max(frame_ms // 2, 10)))])],
        sliders=[dict(active=0, x=0.0, y=-0.2, len=1.0, currentvalue=dict(prefix="Time: "),
                      steps=[dict(label=f"{res.t_h[k]:.3g} h", method="animate",
                                  args=[[f"{k}"], dict(frame=dict(duration=0, redraw=True), mode="immediate")])
                             for k in idx])],
        legend=dict(orientation="h", y=1.18), showlegend=True)
    return style(fig, None, 640)
