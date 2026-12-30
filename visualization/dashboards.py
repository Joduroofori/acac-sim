"""Supporting figures (isotherms, hydraulics) and Matplotlib exports for reports."""
from __future__ import annotations

import io
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from core.parameters import IsothermParams  # noqa: E402
from models import adsorption_equilibrium as eq  # noqa: E402
from models.fluid_dynamics import compute_hydraulics  # noqa: E402
from models.column_geometry import compute_geometry  # noqa: E402

from .theme import NAVY, ORANGE, SERIES, TEAL, style  # noqa: E402


def fmt_sig(x, sig=3, unit=""):
    """Format with limited significant figures to avoid unjustified precision."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "not reached"
    s = f"{x:.{sig}g}"
    return f"{s} {unit}".strip()


def isotherm_figure(iso_list: list[tuple[str, IsothermParams]], C_max, data=None, C0=None):
    C = np.linspace(0, C_max, 300)
    fig = go.Figure()
    for i, (label, p) in enumerate(iso_list):
        fig.add_trace(go.Scatter(x=C, y=eq.q_eq(C, p), mode="lines", name=label,
                                 line=dict(color=SERIES[i % len(SERIES)], width=3)))
    if data is not None:
        fig.add_trace(go.Scatter(x=data[0], y=data[1], mode="markers", name="Uploaded equilibrium data",
                                 marker=dict(color=NAVY, size=9, symbol="circle-open", line=dict(width=2))))
    if C0:
        fig.add_vline(x=C0, line=dict(color=ORANGE, dash="dash"), annotation_text="feed C₀")
    fig.update_xaxes(title="Equilibrium liquid concentration C [mg/L]")
    fig.update_yaxes(title="Equilibrium uptake q* [mg/g]")
    return style(fig, "Adsorption isotherm(s) – illustrative parameters", 430)


def pressure_drop_vs_flow(col, flows):
    dps, Res = [], []
    for Q in flows:
        h = compute_hydraulics(replace(col, flow_mL_min=float(Q)))
        dps.append(h.dP_Pa / 1000)
        Res.append(h.Re_ergun)
    fig = go.Figure(go.Scatter(x=flows, y=dps, mode="lines+markers", line=dict(color=NAVY, width=3),
                               name="Ergun ΔP"))
    fig.add_vline(x=col.flow_mL_min, line=dict(color=TEAL, dash="dash"), annotation_text="current Q")
    fig.update_xaxes(title="Flow rate Q [mL/min]")
    fig.update_yaxes(title="Frictional pressure drop ΔP [kPa]")
    return style(fig, "Ergun pressure drop vs. flow rate (clean bed)", 380)


# ---------------------------------------------------------------- matplotlib (reports)
def _mpl_style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11, color=NAVY, loc="left")
    ax.grid(alpha=0.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def mpl_breakthrough(res, threshold, t_b_h, extra=None, exp=None):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(res.t_h, res.C_out / res.C0, color=NAVY, lw=2.2, label="1-D transport model")
    if extra:
        for i, (n, y) in enumerate(extra.items()):
            ax.plot(res.t_h, y, lw=1.6, ls="--", color=SERIES[(i + 1) % len(SERIES)], label=n)
    if exp is not None:
        ax.plot(exp[0], exp[1], "o", mfc="none", color=NAVY, label="Measured")
    ax.axhline(threshold, color=ORANGE, ls="--", lw=1)
    if t_b_h:
        ax.axvline(t_b_h, color=ORANGE, ls=":", lw=1)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=8, frameon=False)
    _mpl_style(ax, "Time [h]", r"$C_{out}/C_0$ [–]", "Breakthrough curve")
    return png_bytes(fig)


def mpl_profiles(res, times_h, q_ref):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for i, t in enumerate(times_h):
        k = int(np.argmin(np.abs(res.t_h - t)))
        c = SERIES[i % len(SERIES)]
        axs[0].plot(res.z_m * 100, res.C[k] / res.C0, color=c, lw=2, label=f"{res.t_h[k]:.3g} h")
        axs[1].plot(res.z_m * 100, res.q[k] / q_ref, color=c, lw=2, ls="--")
    _mpl_style(axs[0], "z from inlet [cm]", r"$C/C_0$", "Liquid concentration")
    _mpl_style(axs[1], "z from inlet [cm]", r"$q/q^*(C_0)$", "Adsorbed loading")
    axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return png_bytes(fig)


def mpl_sweep(curves_df, label):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, (v, g) in enumerate(curves_df.groupby("value")):
        ax.plot(g["time_h"], g["C_over_C0"], lw=2, color=SERIES[i % len(SERIES)], label=f"{v:g}")
    ax.legend(title=label, fontsize=8, frameon=False)
    ax.set_ylim(-0.02, 1.05)
    _mpl_style(ax, "Time [h]", r"$C_{out}/C_0$", f"Sensitivity: {label}")
    return png_bytes(fig)


def equation_png(latex, fontsize=15):
    """Render a mathtext equation to PNG bytes (for DOCX/PDF reports)."""
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${latex}$", fontsize=fontsize, color="black")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", pad_inches=0.05, transparent=False,
                facecolor="white")
    plt.close(fig)
    return buf.getvalue()
