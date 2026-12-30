"""Schematic of the fixed-bed column coloured by the computed liquid concentration.

Colour legend: pale blue = clean water (C/C0 ~ 0), teal = intermediate,
orange/red = close to feed concentration (C/C0 ~ 1). The colour of each axial
cell is the model-computed C/C0 in that cell, so a broad mass-transfer zone
appears as a broad colour gradient rather than a sharp line.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from .theme import CONC_SCALE, GREY, NAVY, ORANGE, TEAL, style


def front_position(profile, z, frac):
    """First axial position (from the inlet) where C/C0 falls to ``frac``.
    None if the whole bed is above (front has left) or below (not entered) the level."""
    p = np.asarray(profile)
    if p[0] < frac:
        return None
    idx = np.where((p[:-1] >= frac) & (p[1:] < frac))[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    return float(z[i] + (p[i] - frac) * (z[i + 1] - z[i]) / (p[i] - p[i + 1]))


def heights(z_cm, H_cm, downward=True):
    z_cm = np.asarray(z_cm)
    return H_cm - z_cm if downward else z_cm


def _h(zpos, H, downward):
    return None if zpos is None else (H - zpos if downward else zpos)


def column_traces(z_cm, prof, H_cm, downward=True, show_colorbar=True, colorbar_x=None):
    hh = heights(z_cm, H_cm, downward)
    # two heatmap columns centred at 0.29 and 0.71 -> cell edges exactly at the inner walls 0.08 and 0.92
    cb = dict(title="C/C₀", len=0.6, thickness=12)
    if colorbar_x is not None:
        cb["x"] = colorbar_x
    heat = go.Heatmap(x=[0.29, 0.71], y=hh, z=np.column_stack([prof, prof]), zmin=0, zmax=1,
                      colorscale=CONC_SCALE, showscale=show_colorbar, colorbar=cb,
                      hovertemplate="height %{y:.2f} cm<br>C/C₀ = %{z:.3f}<extra></extra>", name="C/C₀")
    lines = []
    for frac, name, dash, color in [(0.5, "Front (C/C₀ = 0.5)", "solid", NAVY),
                                    (0.95, "MTZ upper edge (0.95)", "dot", ORANGE),
                                    (0.05, "MTZ lower edge (0.05)", "dot", TEAL)]:
        h = _h(front_position(prof, z_cm, frac), H_cm, downward)
        lines.append(go.Scatter(x=[0.05, 0.95], y=[h, h], mode="lines", name=name,
                                line=dict(color=color, width=3 if frac == 0.5 else 2, dash=dash),
                                hoverinfo="name"))
    return [heat] + lines


def column_shapes(H_cm, downward=True, xref="x", yref="y"):
    pad = 0.12 * H_cm
    shapes = [
        dict(type="rect", x0=0.08, x1=0.92, y0=-pad, y1=H_cm + pad, line=dict(color=NAVY, width=4),
             xref=xref, yref=yref, layer="above"),
        dict(type="line", x0=0.08, x1=0.92, y0=0, y1=0, line=dict(color=GREY, width=2, dash="dash"),
             xref=xref, yref=yref),
        dict(type="line", x0=0.08, x1=0.92, y0=H_cm, y1=H_cm, line=dict(color=GREY, width=2, dash="dash"),
             xref=xref, yref=yref),
    ]
    return shapes


def column_annotations(H_cm, downward=True, xref="x", yref="y"):
    pad = 0.12 * H_cm
    top, bot = H_cm + pad, -pad
    inlet_y, outlet_y = (top, bot) if downward else (bot, top)
    ax_in = -40 if downward else 40
    return [
        dict(x=0.5, y=inlet_y, xref=xref, yref=yref, text="<b>Inlet</b> (C₀)", showarrow=True,
             arrowhead=3, arrowsize=1.5, arrowcolor=NAVY, ax=0, ay=ax_in, font=dict(color=NAVY)),
        dict(x=0.5, y=outlet_y, xref=xref, yref=yref, text="<b>Outlet</b> (C_out)",
             showarrow=True, arrowhead=3, arrowsize=1.5, arrowcolor=NAVY, ax=0, arrowside="start",
             ay=-ax_in, font=dict(color=NAVY)),
        dict(x=0.0, y=H_cm / 2, xref=xref, yref=yref, text=("flow<br>↓" if downward else "↑<br>flow"),
             showarrow=False, font=dict(size=13, color=GREY), xanchor="right"),
    ]


def column_figure(res, t_h, H_cm, downward=True):
    k = int(np.argmin(np.abs(res.t_h - t_h)))
    prof = res.C[k] / res.C0
    fig = go.Figure(column_traces(res.z_m * 100, prof, H_cm, downward))
    fig.update_layout(shapes=column_shapes(H_cm, downward), annotations=column_annotations(H_cm, downward))
    fig.update_xaxes(visible=False, range=[-0.15, 1.1])
    fig.update_yaxes(title="Height above bed bottom [cm]", range=[-0.35 * H_cm, 1.35 * H_cm], zeroline=False)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.08))
    return style(fig, f"Column at t = {res.t_h[k]:.3g} h (activated carbon bed)", 560)
