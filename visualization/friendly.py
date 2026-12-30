"""Plain-language figures for the guided tour (no jargon on the axes)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .theme import AMBER, FULL_SCALE, GREEN, GREY, INK, ORANGE, RED, TEAL, style


def time_scale(t_h_max: float):
    """(divisor, label) so the axis reads in hours, days or weeks."""
    if t_h_max <= 72:
        return 1.0, "hours"
    if t_h_max <= 24 * 60:
        return 24.0, "days"
    return 24.0 * 7, "weeks"


def leak_curve_figure(res, limit_frac, t_clean_h, t_used_h=None, height=430):
    """'How much contaminant gets through' over time, with the clean-enough zone shaded."""
    div, unit = time_scale(float(res.t_h[-1]))
    t = res.t_h / div
    y = res.C_out / res.C0 * 100.0
    lim = limit_frac * 100.0
    fig = go.Figure()
    fig.add_hrect(y0=0, y1=lim, fillcolor=GREEN, opacity=0.10, line_width=0)
    fig.add_hrect(y0=lim, y1=90, fillcolor=AMBER, opacity=0.08, line_width=0)
    fig.add_hrect(y0=90, y1=105, fillcolor=RED, opacity=0.08, line_width=0)
    fig.add_trace(go.Scatter(x=t, y=y, mode="lines", name="Contaminant leaving the filter",
                             line=dict(color=INK, width=4), fill=None,
                             hovertemplate="%{x:.3g} " + unit + "<br>%{y:.1f}% of incoming<extra></extra>"))
    fig.add_hline(y=lim, line=dict(color=GREEN, dash="dash", width=2),
                  annotation_text=f"Your limit ({lim:.3g}%)", annotation_position="bottom right",
                  annotation_font=dict(color=GREEN))
    if t_clean_h:
        fig.add_vline(x=t_clean_h / div, line=dict(color=ORANGE, width=2.5))
        fig.add_trace(go.Scatter(x=[t_clean_h / div], y=[lim], mode="markers+text", name="Filter reaches the limit",
                                 text=[f"clean until {t_clean_h / div:.3g} {unit} "], textposition="top left",
                                 marker=dict(size=14, color=ORANGE, line=dict(color="#fff", width=2)),
                                 textfont=dict(color=INK, size=14)))
    fig.add_annotation(x=0.01, y=0.30, xref="paper", yref="paper", text="✔ clean enough", showarrow=False,
                       xanchor="left", font=dict(color="#1E7A50", size=12))
    fig.add_annotation(x=0.99, y=0.97, xref="paper", yref="paper", text="✖ filter used up", showarrow=False,
                       xanchor="right", yanchor="top", font=dict(color="#B4262B", size=12))
    fig.update_xaxes(title=f"Time ({unit})")
    fig.update_yaxes(title="Contaminant leaving, as % of what goes in", range=[-2, 105])
    fig.update_layout(legend=dict(orientation="h", y=-0.22), margin=dict(t=70))
    return style(fig, "How long does the filter keep the water clean?", height)


def _bed_columns(res, k, q_ref, H_cm, downward=True):
    z_cm = res.z_m * 100.0
    h = (H_cm - z_cm) if downward else z_cm
    order = np.argsort(h)
    w = np.clip(res.C[k] / res.C0, 0, 1)[order]
    c = np.clip(res.q[k] / max(q_ref, 1e-12), 0, 1)[order]
    return h[order], w, c


def story_animation(res, H_cm, q_ref, limit_frac, t_clean_h, downward=True, n_frames=48, frame_ms=140):
    """Animated 'watch the filter fill up' figure: water + carbon columns and the leak curve."""
    div, unit = time_scale(float(res.t_h[-1]))
    idx = np.unique(np.linspace(0, len(res.t_s) - 1, n_frames).astype(int))
    y = res.C_out / res.C0 * 100.0
    lim = limit_frac * 100.0

    def frame_data(k):
        h, w, c = _bed_columns(res, k, q_ref, H_cm, downward)
        hm_w = go.Heatmap(z=np.column_stack([w, w]) * 100, x=[0.0, 1.0], y=h, coloraxis="coloraxis",
                          hovertemplate="height %{y:.1f} cm<br>%{z:.0f}% of incoming<extra>water</extra>")
        hm_c = go.Heatmap(z=np.column_stack([c, c]) * 100, x=[1.4, 2.4], y=h, coloraxis="coloraxis2",
                          hovertemplate="height %{y:.1f} cm<br>carbon %{z:.0f}% full<extra>carbon</extra>")
        mk = go.Scatter(x=[res.t_h[k] / div], y=[y[k]], mode="markers",
                        marker=dict(size=14, color=ORANGE, line=dict(color="#fff", width=2)),
                        showlegend=False, hoverinfo="skip")
        return [hm_w, hm_c, mk]

    fig = make_subplots(rows=1, cols=2, column_widths=[0.38, 0.62], horizontal_spacing=0.09,
                        subplot_titles=("Inside the filter", "What comes out"))
    d0 = frame_data(idx[0])
    fig.add_trace(d0[0], 1, 1)
    fig.add_trace(d0[1], 1, 1)
    fig.add_trace(go.Scatter(x=res.t_h / div, y=y, mode="lines", line=dict(color=INK, width=3.5),
                             showlegend=False, hoverinfo="skip"), 1, 2)
    fig.add_trace(d0[2], 1, 2)
    fig.add_hline(y=lim, line=dict(color=GREEN, dash="dash", width=2), row=1, col=2)
    frames = [go.Frame(data=frame_data(k), traces=[0, 1, 3], name=f"{k}") for k in idx]
    fig.frames = frames
    top = H_cm
    flow_in, flow_out = ("↓ water in", "↓ water out") if downward else ("↑ water in", "↑ water out")
    fig.update_layout(
        coloraxis=dict(colorscale=[[0, "#E8F5FA"], [0.25, "#9ED3E6"], [0.6, "#2E8FB0"], [1, "#16365F"]],
                       cmin=0, cmax=100, colorbar=dict(title="Water<br>contaminant %", x=1.02, len=0.42, y=0.80,
                                                       thickness=10)),
        coloraxis2=dict(colorscale=FULL_SCALE, cmin=0, cmax=100,
                        colorbar=dict(title="Carbon<br>full %", x=1.02, len=0.42, y=0.25, thickness=10)))
    fig.update_layout(margin=dict(r=110))
    fig.update_xaxes(visible=False, range=[-0.2, 2.6], row=1, col=1)
    fig.update_yaxes(title="Height in the filter (cm)", range=[-0.12 * top, 1.18 * top], row=1, col=1,
                     autorange=False)
    fig.add_annotation(x=0.5, y=1.07 * top if downward else -0.07 * top, text="<b>Water</b>", showarrow=False,
                       xref="x", yref="y", font=dict(size=13, color=INK))
    fig.add_annotation(x=1.9, y=1.07 * top if downward else -0.07 * top, text="<b>Carbon</b>", showarrow=False,
                       xref="x", yref="y", font=dict(size=13, color=INK))
    fig.update_xaxes(title=f"Time ({unit})", row=1, col=2)
    fig.update_yaxes(title="Leaking out, % of incoming", range=[-2, 105], row=1, col=2)
    if t_clean_h:
        fig.add_vline(x=t_clean_h / div, line=dict(color=ORANGE, width=2, dash="dot"), row=1, col=2)

    def play(ms):
        return [None, dict(frame=dict(duration=ms, redraw=True), fromcurrent=True,
                           transition=dict(duration=0), mode="immediate")]

    fig.update_layout(
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=-0.14, xanchor="left", showactive=False,
                          buttons=[dict(label="▶ Play", method="animate", args=play(frame_ms)),
                                   dict(label="⏸ Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False),
                                                           mode="immediate", transition=dict(duration=0))]),
                                   dict(label="⏮ Start again", method="animate",
                                        args=[[f"{idx[0]}"], dict(frame=dict(duration=0, redraw=True),
                                                                  mode="immediate")]),
                                   dict(label="⏩ Faster", method="animate", args=play(max(frame_ms // 3, 20)))])],
        sliders=[dict(active=0, x=0.0, y=-0.2, len=1.0, currentvalue=dict(prefix="Time: ", font=dict(size=14)),
                      steps=[dict(label=f"{res.t_h[k] / div:.2g}", method="animate",
                                  args=[[f"{k}"], dict(frame=dict(duration=0, redraw=True), mode="immediate")])
                             for k in idx])])
    return style(fig, None, 560)


def whatif_figure(labels, hours, baseline_h):
    """Horizontal bars: clean time of each what-if versus the current design."""
    div, unit = time_scale(max(hours + [baseline_h]))
    cols = [TEAL if h >= baseline_h else RED for h in hours]
    order = list(np.argsort(hours))
    fig = go.Figure(go.Bar(y=[labels[i] for i in order], x=[hours[i] / div for i in order], orientation="h",
                           marker_color=[cols[i] for i in order],
                           text=[f"{hours[i] / div:.3g} {unit}" for i in order], textposition="outside"))
    fig.add_vline(x=baseline_h / div, line=dict(color=INK, dash="dash", width=2),
                  annotation_text="your current design", annotation_position="top")
    fig.update_xaxes(title=f"How long the water stays clean ({unit})")
    return style(fig, "What if something changed?", 330)


def cost_figure(df, sweet_idx, target_h=None):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df["bed_height_cm"], y=df["cost_per_m3"], mode="lines+markers",
                             name="Cost per m³ of clean water", line=dict(color=TEAL, width=3.5)), secondary_y=False)
    fig.add_trace(go.Scatter(x=df["bed_height_cm"], y=df["clean_time_h"], mode="lines", name="Clean time (hours)",
                             line=dict(color=INK, width=2, dash="dot")), secondary_y=True)
    if sweet_idx is not None:
        r = df.loc[sweet_idx]
        fig.add_trace(go.Scatter(x=[r["bed_height_cm"]], y=[r["cost_per_m3"]], mode="markers+text",
                                 text=["  sweet spot"], textposition="top left", name="Sweet spot",
                                 marker=dict(size=16, color=ORANGE, line=dict(color="#fff", width=2))),
                      secondary_y=False)
    if target_h:
        fig.add_hline(y=target_h, line=dict(color=GREEN, dash="dash"), secondary_y=True,
                      annotation_text="your target time", annotation_position="bottom right")
    fig.update_xaxes(title="Height of carbon (cm)")
    fig.update_yaxes(title="Cost per m³ treated", secondary_y=False, rangemode="tozero")
    fig.update_yaxes(title="Clean time (hours)", secondary_y=True, rangemode="tozero", showgrid=False)
    fig.update_layout(legend=dict(orientation="h", y=-0.25))
    return style(fig, "Taller bed vs. cost: where do returns diminish?", 440)
