"""Guided tour: a six-step, plain-language path through the simulator for people with no
adsorption background. It drives exactly the same model and parameter objects as the Expert lab
(``st.session_state.col / iso / kin``), so both views always agree.

Steps: 1 Learn · 2 Describe · 3 Results · 4 What if · 5 Design · 6 Share
"""
from __future__ import annotations

import re

from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st

from core import friendly_units as fu
from core.parameters import (ColumnParams, IsothermParams, KineticParams, from_json, to_json)
from core.validation import ValidationError
from models import adsorption_kinetics as akin
from models.column_geometry import compute_geometry
from models.fluid_dynamics import compute_hydraulics
from reports import report_generator as rg
from simulations import design_optimizer as do
from simulations import simulation_engine as se
from visualization import friendly as fig_

STEPS = ["1 · Learn", "2 · Describe", "3 · Results", "4 · What if?", "5 · Design", "6 · Share"]

# ----------------------------------------------------------------------------- presets
SCENARIOS = {
    "community": dict(label="🏫 Community water filter", blurb="A large filter at a school or borehole removing a "
                      "low-level contaminant.", diameter=15.0, height=80.0, flow=1.5, flow_unit="L/min",
                      C0=2.0, C0_unit="mg/L (ppm)", affinity="Strongly", speed="Medium", grain="Typical granules (1 mm)",
                      limit_pct=10.0),
    "lab": dict(label="🧪 Laboratory column", blurb="A small glass tube used in a university experiment.",
                diameter=2.5, height=15.0, flow=20.0, flow_unit="mL/min", C0=50.0, C0_unit="mg/L (ppm)",
                affinity="Strongly", speed="Medium", grain="Typical granules (1 mm)", limit_pct=10.0),
    "plant": dict(label="🏭 Small treatment unit", blurb="A vessel at a factory or small water works.",
                  diameter=60.0, height=120.0, flow=20.0, flow_unit="L/min", C0=1.0, C0_unit="mg/L (ppm)",
                  affinity="Strongly", speed="Medium", grain="Typical granules (1 mm)", limit_pct=5.0),
    "trace": dict(label="💧 Trace pollutants (µg/L)", blurb="Very dilute micropollutants, such as pesticide traces.",
                  diameter=20.0, height=100.0, flow=3.0, flow_unit="L/min", C0=5.0, C0_unit="µg/L (ppb)",
                  affinity="Very strongly", speed="Medium", grain="Typical granules (1 mm)", limit_pct=10.0),
}

AFFINITY = {   # how strongly the carbon holds the contaminant -> illustrative Langmuir parameters
    "Weakly": dict(q_max=30.0, K_L=0.01, hint="Carbon only loosely holds it. Expect a short run."),
    "Moderately": dict(q_max=60.0, K_L=0.05, hint="A typical, middling case."),
    "Strongly": dict(q_max=100.0, K_L=0.10, hint="Carbon holds it well, which is common for organic pollutants."),
    "Very strongly": dict(q_max=200.0, K_L=0.50, hint="Carbon grabs it very effectively."),
}
SPEED = {      # how fast the contaminant gets into the grains -> k_LDF [1/s]
    "Slow": 1.0e-4, "Medium": 5.0e-4, "Fast": 2.0e-3, "Estimate for me": None,
}
GRAINS = {"Fine (0.4 mm)": 0.4, "Typical granules (1 mm)": 1.0, "Coarse (2.5 mm)": 2.5}


# ----------------------------------------------------------------------------- state helpers
def _set_scenario(key):
    sc = SCENARIOS[key]
    ss = st.session_state
    ss["g_scen"] = key
    ss["g_diam"], ss["g_height"] = sc["diameter"], sc["height"]
    ss["g_flow"], ss["g_flow_unit"] = sc["flow"], sc["flow_unit"]
    ss["g_c0"], ss["g_c0_unit"] = sc["C0"], sc["C0_unit"]
    ss["g_aff"], ss["g_speed"], ss["g_grain"] = sc["affinity"], sc["speed"], sc["grain"]
    ss["g_limit_mode"], ss["g_limit_pct"] = "Percentage of the incoming level", sc["limit_pct"]
    ss["g_abs_limit"] = 0.1


G_KEYS = ["g_scen", "g_diam", "g_height", "g_flow", "g_flow_unit", "g_c0", "g_c0_unit", "g_aff", "g_speed",
          "g_grain", "g_limit_mode", "g_limit_pct", "g_abs_limit"]


def _init():
    if "g_scen" in st.session_state:
        for k in G_KEYS:            # keep step-2 answers alive while other steps are shown
            if k in st.session_state:
                st.session_state[k] = st.session_state[k]
    if "g_scen" not in st.session_state:
        _set_scenario("community")
        st.session_state["g_nav"] = STEPS[0]
        st.session_state["g_run"] = False


def _goto(step_index):
    st.session_state["g_nav"] = STEPS[max(0, min(step_index, len(STEPS) - 1))]


def _step_index():
    return STEPS.index(st.session_state.get("g_nav", STEPS[0]))


def _build():
    """Translate the plain-language answers into model objects. Returns (col, iso, kin, threshold, notes)."""
    ss = st.session_state
    notes = []
    flow = fu.flow_to_mL_min(ss["g_flow"], ss["g_flow_unit"])
    c0 = fu.conc_to_mg_L(ss["g_c0"], ss["g_c0_unit"])
    col = replace(ColumnParams(), diameter_cm=float(ss["g_diam"]), bed_height_cm=float(ss["g_height"]),
                  flow_mL_min=float(flow), C0_mg_L=float(c0), particle_diameter_mm=GRAINS[ss["g_grain"]])
    col.sources = {k: "user" for k in col.sources}
    a = AFFINITY[ss["g_aff"]]
    iso = IsothermParams(model="Langmuir", q_max=a["q_max"], K_L=a["K_L"], source="assumed")
    if SPEED[ss["g_speed"]] is None:
        est = akin.estimate_kldf(col, iso)
        kin = KineticParams(k_LDF=float(est["k_LDF"]), source="calculated")
        notes.append(f"Speed estimated from grain size and flow: {est['controlling']} is the slower step.")
    else:
        kin = KineticParams(k_LDF=SPEED[ss["g_speed"]], source="assumed")
    if ss["g_limit_mode"].startswith("Percentage"):
        thr = float(ss["g_limit_pct"]) / 100.0
    else:
        lim = fu.conc_to_mg_L(ss["g_abs_limit"], ss["g_c0_unit"])
        thr = lim / c0
    return col, iso, kin, thr, notes


@st.cache_data(show_spinner=False, max_entries=96)
def _solve(params_json: str):
    p = from_json(params_json)
    return se.run_transport(p["ColumnParams"], p["IsothermParams"], p["KineticParams"], p["TransportSettings"])


def _solve_safe(col, iso, kin, settings):
    try:
        return _solve(to_json(col, iso, kin, settings)), None
    except ValidationError as e:
        return None, "; ".join(f"{i.field}: {i.message}" for i in e.issues)
    except Exception as e:                                         # solver failure
        return None, str(e)


@st.cache_data(show_spinner=False, max_entries=24)
def _cost_curve(params_json, thr, heights, cost_tuple):
    p = from_json(params_json)
    return do.cost_curve(p["ColumnParams"], p["IsothermParams"], p["KineticParams"], p["TransportSettings"],
                         thr, list(heights), do.CostParams(*cost_tuple))


@st.cache_data(show_spinner=False, max_entries=24)
def _min_height(params_json, thr, target_h):
    p = from_json(params_json)
    H, msg = do.min_height_for_target(p["ColumnParams"], p["IsothermParams"], p["KineticParams"],
                                      p["TransportSettings"], target_h, thr)
    if H is not None:                                              # verify on a finer grid, nudge up if needed
        for _ in range(8):
            t = do.breakthrough_time_h(replace(p["ColumnParams"], bed_height_cm=H), p["IsothermParams"],
                                       p["KineticParams"], p["TransportSettings"], thr, cells=70)
            if t is not None and t >= target_h:
                break
            H *= 1.02
    return H, msg


@st.cache_data(show_spinner=False, max_entries=24)
def _max_flow(params_json, thr, target_h):
    p = from_json(params_json)
    return do.max_flow_for_target(p["ColumnParams"], p["IsothermParams"], p["KineticParams"],
                                  p["TransportSettings"], target_h, thr)


# ----------------------------------------------------------------------------- small UI pieces
def _kpi(col, label, value, sub, kind="teal"):
    col.markdown(f"<div class='kpi {kind}'><div class='lab'>{label}</div><div class='val'>{value}</div>"
                 f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)


def _note(text, level=""):
    st.markdown(f"<div class='note {level}'>{text}</div>", unsafe_allow_html=True)


def _chips(items):
    lvl = {"good": "good", "info": "info", "warn": "warn", "bad": "bad"}
    st.markdown("".join(f"<span class='chip {lvl.get(l, 'info')}'>{t}</span>" for l, t in items),
                unsafe_allow_html=True)


def _nav_buttons(i, can_next=True, next_label="Next →"):
    c1, c2, c3 = st.columns([1, 4, 1])
    if i > 0:
        c1.button("← Back", key=f"back{i}", on_click=_goto, args=(i - 1,))
    if i < len(STEPS) - 1 and can_next:
        c3.button(next_label, key=f"next{i}", type="primary", on_click=_goto, args=(i + 1,))


# ----------------------------------------------------------------------------- step 1: learn
FILTER_DEMO = """
<style>
@keyframes fall {0%{transform:translateY(0);opacity:0} 8%{opacity:1} 92%{opacity:1} 100%{transform:translateY(235px);opacity:0}}
@keyframes stick {0%{transform:translateY(0);opacity:0} 10%{opacity:1} 50%{transform:translateY(95px);opacity:1}
  62%{transform:translateY(95px);opacity:.25} 100%{transform:translateY(95px);opacity:0}}
.w{animation:fall 4.2s linear infinite} .c{animation:stick 4.2s ease-in infinite}
</style>
<svg viewBox="0 0 520 300" width="100%" style="max-width:640px;display:block;margin:auto">
  <rect x="170" y="40" width="180" height="210" rx="14" fill="#F3F8FA" stroke="#10243E" stroke-width="4"/>
  <g fill="#7A6A5A" opacity=".85">
    <circle cx="195" cy="75" r="7"/><circle cx="225" cy="70" r="7"/><circle cx="255" cy="76" r="7"/><circle cx="285" cy="70" r="7"/><circle cx="315" cy="75" r="7"/>
    <circle cx="210" cy="100" r="7"/><circle cx="240" cy="104" r="7"/><circle cx="270" cy="100" r="7"/><circle cx="300" cy="104" r="7"/><circle cx="332" cy="100" r="7"/>
    <circle cx="195" cy="128" r="7"/><circle cx="225" cy="132" r="7"/><circle cx="255" cy="128" r="7"/><circle cx="285" cy="132" r="7"/><circle cx="315" cy="128" r="7"/>
    <circle cx="210" cy="156" r="7"/><circle cx="240" cy="160" r="7"/><circle cx="270" cy="156" r="7"/><circle cx="300" cy="160" r="7"/><circle cx="332" cy="156" r="7"/>
    <circle cx="195" cy="184" r="7"/><circle cx="225" cy="188" r="7"/><circle cx="255" cy="184" r="7"/><circle cx="285" cy="188" r="7"/><circle cx="315" cy="184" r="7"/>
    <circle cx="210" cy="212" r="7"/><circle cx="240" cy="216" r="7"/><circle cx="270" cy="212" r="7"/><circle cx="300" cy="216" r="7"/><circle cx="332" cy="212" r="7"/>
  </g>
  <g>
    <circle class="c" cx="205" cy="22" r="6" fill="#E5484D" style="animation-delay:0s"/>
    <circle class="c" cx="240" cy="22" r="6" fill="#E5484D" style="animation-delay:.9s"/>
    <circle class="c" cx="275" cy="22" r="6" fill="#E5484D" style="animation-delay:1.8s"/>
    <circle class="c" cx="310" cy="22" r="6" fill="#E5484D" style="animation-delay:2.7s"/>
    <circle class="c" cx="335" cy="22" r="6" fill="#E5484D" style="animation-delay:3.4s"/>
    <circle class="w" cx="222" cy="22" r="5" fill="#2E8FB0" style="animation-delay:.4s"/>
    <circle class="w" cx="258" cy="22" r="5" fill="#2E8FB0" style="animation-delay:1.3s"/>
    <circle class="w" cx="292" cy="22" r="5" fill="#2E8FB0" style="animation-delay:2.2s"/>
    <circle class="w" cx="324" cy="22" r="5" fill="#2E8FB0" style="animation-delay:3.1s"/>
  </g>
  <text x="30" y="30" font-size="14" fill="#E5484D" font-weight="700">Dirty water in</text>
  <text x="30" y="46" font-size="12" fill="#6B7A90">(contaminant = red dots)</text>
  <text x="30" y="150" font-size="14" fill="#7A6A5A" font-weight="700">Carbon grains</text>
  <text x="30" y="166" font-size="12" fill="#6B7A90">(full of tiny pores)</text>
  <text x="360" y="276" font-size="14" fill="#2E8FB0" font-weight="700">Clean water out</text>
</svg>
"""


def _step_learn():
    st.markdown("### The big idea, in one minute")
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown(FILTER_DEMO, unsafe_allow_html=True)
    with c2:
        st.markdown(
            "**Activated carbon is like a sponge made of rock.** Each tiny grain is riddled with microscopic "
            "pores, so a spoonful has the surface area of a football pitch.\n\n"
            "When polluted water flows through a bed of these grains, the contaminant molecules **stick to the "
            "surface** of the pores. This is called **adsorption**. The water that comes out is cleaner.\n\n"
            "But the carbon has only so much room. Over time the grains near the top fill up and the "
            "contaminant gradually **reaches further down** the filter. Eventually it starts to leak out of the "
            "bottom. That moment is what engineers call **breakthrough**.")
    st.markdown("### The question this app answers")
    _note("<b>How long will my filter keep the water clean enough, and how should I design it?</b> "
          "A real physics model of the column predicts it, so you can test ideas on screen instead of in a "
          "costly experiment.")
    st.markdown("### Five things decide the answer")
    cols = st.columns(5)
    items = [("💧", "How dirty is the water?", "More contaminant fills the carbon faster."),
             ("🚰", "How fast does it flow?", "Fast flow gives the carbon less time to work."),
             ("📏", "How much carbon?", "More carbon means more room to hold contaminant."),
             ("🧲", "How strongly does carbon hold it?", "Depends on the contaminant. Needs lab data for certainty."),
             ("⏱️", "How quickly does it stick?", "Slow uptake lets contaminant slip through.")]
    for c, (ic, t, d) in zip(cols, items):
        c.markdown(f"<div class='card' style='height:100%'><div style='font-size:1.8rem'>{ic}</div>"
                   f"<b>{t}</b><br><span class='sub' style='color:#6B7A90;font-size:.9rem'>{d}</span></div>",
                   unsafe_allow_html=True)
    with st.expander("📖 Plain-English glossary"):
        st.markdown(
            "* **Adsorption**: contaminant molecules sticking to a surface (not soaking in like absorption).\n"
            "* **Activated carbon**: charcoal treated to be extremely porous, so it has huge surface area.\n"
            "* **Breakthrough**: the point where the filter starts to let contaminant through.\n"
            "* **Contact time (EBCT)**: how many minutes the water spends inside the carbon.\n"
            "* **Saturated / exhausted**: a grain or filter that has no room left.\n"
            "* **Isotherm**: a graph of how much contaminant carbon can hold at a given water concentration.\n"
            "* **Unused bed**: the last stretch of carbon that is still fresh when leaking begins. It acts as a "
            "safety margin.")
    _note("The example strengths in this app are <b>illustrative</b>, not measured for any real carbon or "
          "contaminant. The behaviour is realistic, but exact times need measured data before real-world "
          "decisions.", "warn")
    st.button("Let's describe a filter →", type="primary", on_click=_goto, args=(1,), key="learn_go")


# ----------------------------------------------------------------------------- step 2: describe
def _step_describe():
    ss = st.session_state
    st.markdown("### Pick an example to start from, then change anything")
    cols = st.columns(len(SCENARIOS))
    for c, (k, sc) in zip(cols, SCENARIOS.items()):
        with c:
            st.markdown(f"<div class='card' style='min-height:110px'><b>{sc['label']}</b><br>"
                        f"<span style='color:#6B7A90;font-size:.88rem'>{sc['blurb']}</span></div>",
                        unsafe_allow_html=True)
            st.button("Use this" if ss["g_scen"] != k else "✓ Selected", key=f"sc_{k}", on_click=_set_scenario,
                      args=(k,), disabled=ss["g_scen"] == k, use_container_width=True)

    st.markdown("### Describe your filter")
    left, right = st.columns(2)
    with left:
        st.markdown("#### 💧 The water")
        a, b = st.columns([2, 1.3])
        a.number_input("How much contaminant is in the incoming water?", min_value=0.0001, step=0.5, key="g_c0",
                       format="%.4g")
        b.selectbox("Unit", list(fu.CONC_UNITS), key="g_c0_unit")
        a, b = st.columns([2, 1.3])
        a.number_input("How fast does the water flow through?", min_value=0.001, step=0.5, key="g_flow",
                       format="%.4g")
        b.selectbox("Unit ", list(fu.FLOW_UNITS), key="g_flow_unit")
        st.markdown("#### 🎯 What counts as 'clean enough'?")
        st.radio("I will measure it as", ["Percentage of the incoming level", "A specific limit"], key="g_limit_mode",
                 horizontal=True, label_visibility="collapsed")
        if ss["g_limit_mode"].startswith("Percentage"):
            st.slider("Water is clean enough while no more than this share of the contaminant gets through (%)",
                      1.0, 50.0, step=1.0, key="g_limit_pct")
        else:
            st.number_input(f"Maximum allowed in the treated water ({ss['g_c0_unit']})", min_value=0.0001,
                            step=0.1, key="g_abs_limit", format="%.4g")
    with right:
        st.markdown("#### 📏 The filter")
        a, b = st.columns(2)
        a.number_input("Width of the tube (cm)", min_value=0.5, max_value=300.0, step=1.0, key="g_diam")
        b.number_input("Depth of carbon (cm)", min_value=1.0, max_value=500.0, step=5.0, key="g_height")
        st.selectbox("Size of the carbon grains", list(GRAINS), key="g_grain",
                     help="Smaller grains work faster but make the water harder to push through.")
        st.markdown("#### 🧲 The carbon and the contaminant")
        st.select_slider("How strongly does the carbon hold this contaminant?", list(AFFINITY), key="g_aff",
                         help="This depends on the specific carbon and contaminant. Lab tests measure it.")
        st.caption(AFFINITY[ss["g_aff"]]["hint"])
        st.select_slider("How quickly does the contaminant get into the grains?", list(SPEED), key="g_speed",
                         help="'Estimate for me' works it out from grain size and flow with standard formulas.")

    col, iso, kin, thr, notes = _build()
    g = compute_geometry(col)
    hyd = compute_hydraulics(col)
    st.markdown("#### Your filter at a glance")
    c = st.columns(4)
    _kpi(c[0], "Carbon inside", fu.pretty_mass_g(g.m_c_g), f"in {g.Vb_m3 * 1000:,.1f} litres of space", "ink")
    _kpi(c[1], "Time in the carbon", f"{g.EBCT_s / 60:.1f} min", "how long water stays in contact", "teal")
    _kpi(c[2], "Incoming contaminant", fu.pretty_conc(col.C0_mg_L), "feed concentration", "amber")
    lim_txt = fu.pretty_conc(thr * col.C0_mg_L)
    _kpi(c[3], "Clean-enough limit", f"{thr * 100:.3g}%", f"≈ {lim_txt} in the treated water", "good")
    problems = []
    if not (0 < thr < 0.99):
        problems.append("The limit must be below the incoming level (and above zero).")
    for n in fu.friendly_checks(col, g, hyd):
        st.markdown(f"<div class='note {n.level if n.level in ('warn', 'bad', 'good') else ''}'>{n.text}</div>",
                    unsafe_allow_html=True)
    for n in notes:
        _note(n)
    for p_ in problems:
        st.error(p_)
    st.button("▶ Run the simulation", type="primary", disabled=bool(problems), key="run_btn",
              on_click=_apply_and_go)


def _apply_and_go():
    ss = st.session_state
    col, iso, kin, thr, _ = _build()
    ss["col"], ss["iso"], ss["kin"], ss["threshold"] = col, iso, kin, float(thr)
    ss["bparams"] = se.consistent_breakthrough_params(col, iso)
    ss["widget_gen"] = ss.get("widget_gen", 0) + 1        # make Expert widgets re-read the new values
    ss["g_run"] = True
    ss["g_report"] = None
    _goto(2)


# ----------------------------------------------------------------------------- shared analysis
def _analysis(S):
    col, iso, kin, thr = S.col, S.iso, S.kin, S.threshold
    with st.spinner("Simulating the filter…"):
        res, err = _solve_safe(col, iso, kin, S.settings)
    if err:
        st.error("The simulation could not be completed: " + err)
        st.info("Try a smaller flow, a deeper bed, or fewer unusual numbers, then run again.")
        return None
    perf = se.performance(res, col, iso, thr, S.exhaustion)
    return dict(col=col, iso=iso, kin=kin, thr=thr, res=res, perf=perf, g=compute_geometry(col),
                hyd=compute_hydraulics(col), ts=se.time_series(res, col),
                trust=se.trust_assessment(res, iso, [*col.sources.values(), iso.source, kin.source]))


def _need_run():
    _note("Describe your filter first, then press <b>Run the simulation</b>.", "warn")
    st.button("← Go to step 2", on_click=_goto, args=(1,), key="needrun")


# ----------------------------------------------------------------------------- step 3: results
def _summary_text(A):
    p, col, g = A["perf"], A["col"], A["g"]
    if p.t_b_s is None:
        return ("In the simulated period the water **never reached your limit**. The filter is likely much "
                "larger than needed, or the limit is very loose.")
    t_h = p.t_b_s / 3600
    return (f"With **{fu.pretty_conc(col.C0_mg_L)}** of contaminant entering at **{col.flow_mL_min / 1000:.3g} "
            f"litres per minute** through **{fu.pretty_mass_g(g.m_c_g)}** of carbon, the treated water stays "
            f"below your limit (**{A['thr'] * 100:.3g}%** of the incoming level) for about "
            f"**{fu.pretty_duration(t_h)}**. That is roughly **{fu.pretty_volume(p.V_treated_tb_L)}** of "
            f"clean water. After that the carbon needs replacing or regenerating.")


def _step_results(S):
    if not S.get("g_run"):
        return _need_run()
    A = _analysis(S)
    if A is None:
        return
    p, res, g, col = A["perf"], A["res"], A["g"], A["col"]
    t_h = p.t_b_s / 3600 if p.t_b_s else None
    st.markdown("<div class='story'>" + re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', _summary_text(A)) + "</div>",
                unsafe_allow_html=True)
    st.write("")
    c = st.columns(4)
    _kpi(c[0], "Water stays clean for", fu.pretty_duration(t_h) if t_h else "—",
         f"before it passes {A['thr'] * 100:.3g}% of the incoming level", "good")
    _kpi(c[1], "Clean water produced", fu.short_volume(p.V_treated_tb_L) if t_h else "—",
         "in one carbon load", "teal")
    per_m3 = g.m_c_g / (p.V_treated_tb_L / 1000) if t_h else None
    _kpi(c[2], "Carbon needed", f"{per_m3:,.0f} g" if per_m3 else "—", "per 1,000 litres of clean water", "amber")
    _kpi(c[3], "Carbon capacity used", f"{p.utilisation_pct:.0f}%" if p.utilisation_pct else "—",
         "of its total holding power by then", "ink")
    st.write("")
    left, right = st.columns([1.35, 1])
    with left:
        st.plotly_chart(fig_.leak_curve_figure(res, A["thr"], t_h), theme=None, key="leak")
    with right:
        st.markdown("#### How to read this")
        st.markdown(
            "* The **dark line** is how much contaminant is still in the water leaving the filter.\n"
            "* At first almost nothing gets through, because the carbon grabs it all.\n"
            "* The line rises as the carbon fills. Where it crosses the **green dashed limit** is your clean-"
            "water time.\n"
            "* The curve is not a sharp step because contaminant spreads along the bed and sticks at a finite "
            "speed. That spread is why a stretch of bed is still fresh when leaking begins.")
        if p.LUB_cm is not None:
            _note(f"When leaking starts, the last <b>{max(p.LUB_cm, 0):.1f} cm</b> of the "
                  f"{col.bed_height_cm:g} cm bed is still unused. That is the safety margin.")
        st.caption(f"Water must be pushed through with about {A['hyd'].dP_Pa / 1000:.2g} kPa of pressure.")
    st.markdown("### Watch it happen")
    st.plotly_chart(fig_.story_animation(res, col.bed_height_cm, p.q_star_C0, A["thr"], t_h), theme=None,
                    key="anim")
    st.caption("Left: blue = contaminant in the water, brown = how full the carbon is. Press ▶ Play, or drag "
               "the slider to any moment in time.")
    tr = A["trust"]
    with st.expander(f"🛡️ How much can I trust this?  ·  {tr['headline']}",
                     expanded=tr["level"] != "good"):
        _chips([(l, t) for l, t in tr["items"]])
    _nav_buttons(2)


# ----------------------------------------------------------------------------- step 4: what if
def _clean_hours(S, col):
    res, err = _solve_safe(col, S.iso, S.kin, S.settings)
    if err:
        return None
    perf = se.performance(res, col, S.iso, S.threshold)
    return perf.t_b_s / 3600 if perf.t_b_s else None


def _step_whatif(S):
    if not S.get("g_run"):
        return _need_run()
    col0 = S.col
    base = _clean_hours(S, col0)
    if not base:
        st.warning("The baseline never reaches your limit, so comparisons are not meaningful.")
        return
    st.markdown("### Change one thing and see what happens")
    c1, c2, c3 = st.columns(3)
    opts = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
    fx = c1.select_slider("Water flow ×", opts, value=1.0, key="w_flow")
    hx = c2.select_slider("Carbon depth ×", [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0], value=1.0, key="w_h")
    cx = c3.select_slider("Contamination ×", opts, value=1.0, key="w_c")
    col1 = replace(col0, flow_mL_min=col0.flow_mL_min * fx, bed_height_cm=col0.bed_height_cm * hx,
                   C0_mg_L=col0.C0_mg_L * cx)
    with st.spinner("Re-running the simulation…"):
        res0, _ = _solve_safe(col0, S.iso, S.kin, S.settings)
        res1, err = _solve_safe(col1, S.iso, S.kin, S.settings)
    if err:
        st.error(err)
        return
    p1 = se.performance(res1, col1, S.iso, S.threshold)
    t1 = p1.t_b_s / 3600 if p1.t_b_s else None
    if t1:
        change = (t1 / base - 1) * 100
        word = "longer" if change >= 0 else "shorter"
        _note(f"New clean time: <b>{fu.pretty_duration(t1)}</b> versus <b>{fu.pretty_duration(base)}</b> now "
              f"({abs(change):.0f}% {word}). Water treated: <b>{fu.pretty_volume(p1.V_treated_tb_L)}</b>.",
              "good" if change >= 0 else "warn")
    div, unit = fig_.time_scale(float(max(res0.t_h[-1], res1.t_h[-1])))
    import plotly.graph_objects as go
    from visualization.theme import INK, ORANGE, TEAL, style
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res0.t_h / div, y=res0.C_out / res0.C0 * 100, name="Your current design",
                             line=dict(color=INK, width=3.5)))
    fig.add_trace(go.Scatter(x=res1.t_h / div, y=res1.C_out / res1.C0 * 100, name="With your change",
                             line=dict(color=ORANGE, width=3.5, dash="dash")))
    fig.add_hline(y=S.threshold * 100, line=dict(color="#2FA66B", dash="dash"),
                  annotation_text="limit", annotation_position="top right")
    fig.update_xaxes(title=f"Time ({unit})")
    fig.update_yaxes(title="Leaking out, % of incoming", range=[-2, 105])
    st.plotly_chart(style(fig, "Current design vs. your change", 380), theme=None, key="wi_fig")

    st.markdown("### Quick comparison of common changes")
    variants = {"Twice the water flow": dict(flow_mL_min=col0.flow_mL_min * 2),
                "Half the water flow": dict(flow_mL_min=col0.flow_mL_min / 2),
                "Twice as much carbon": dict(bed_height_cm=col0.bed_height_cm * 2),
                "Half as much carbon": dict(bed_height_cm=col0.bed_height_cm / 2),
                "Twice as contaminated": dict(C0_mg_L=col0.C0_mg_L * 2),
                "Half as contaminated": dict(C0_mg_L=col0.C0_mg_L / 2)}
    labels, hours = [], []
    with st.spinner("Comparing six variations…"):
        for lab, kw in variants.items():
            t = _clean_hours(S, replace(col0, **kw))
            if t:
                labels.append(lab)
                hours.append(t)
    if hours:
        st.plotly_chart(fig_.whatif_figure(labels, hours, base), theme=None, key="wi_bars")
    st.caption("Tip: carbon depth and flow trade off almost one-for-one. Contamination matters most when the "
               "carbon holds the contaminant only moderately.")
    _nav_buttons(3)


# ----------------------------------------------------------------------------- step 5: design
def _step_design(S):
    if not S.get("g_run"):
        return _need_run()
    A = _analysis(S)
    if A is None:
        return
    col, thr = A["col"], A["thr"]
    base_h = A["perf"].t_b_s / 3600 if A["perf"].t_b_s else 24.0
    st.markdown("### Set a goal and let the app size the filter")
    a, b, c = st.columns([1.2, 1, 1])
    unit = b.selectbox("Unit of time", ["hours", "days", "weeks"], index=1 if base_h > 48 else 0, key="d_unit")
    mult = {"hours": 1, "days": 24, "weeks": 168}[unit]
    target = a.number_input("I want the water to stay clean for at least", min_value=0.1,
                            value=float(max(round(base_h * 1.5 / mult, 1), 0.5)), step=1.0, key=f"d_target_{unit}")
    target_h = target * mult
    c.metric("Currently", fu.pretty_duration(base_h))
    with st.expander("💰 Cost assumptions (illustrative, change to your local prices)", expanded=False):
        k1, k2, k3, k4 = st.columns(4)
        price = k1.number_input("Carbon price per kg", 0.0, 1e4, 3.0, 0.5, key="d_price")
        fixed = k2.number_input("Fixed cost per carbon change-out", 0.0, 1e6, 40.0, 5.0, key="d_fixed")
        vessel = k3.number_input("Vessel cost per litre of bed", 0.0, 1e4, 1.5, 0.5, key="d_vessel")
        power = k4.number_input("Electricity per kWh", 0.0, 10.0, 0.15, 0.05, key="d_power")
        st.caption("Costs are for comparing designs, not for quoting. Currency is whatever you enter.")
    pj = to_json(A["col"], A["iso"], A["kin"], S.settings)
    if st.button("🔎 Find the best design", type="primary", key="d_go"):
        S["g_design"] = dict(target_h=target_h, price=price, fixed=fixed, vessel=vessel, power=power)
    D = S.get("g_design")
    if D:
        with st.spinner("Searching bed sizes with the full column model… (about 10 seconds)"):
            H, msg = _min_height_for_target_wrapper(pj, thr, D["target_h"])
            Qmax, qmsg = _max_flow(pj, thr, D["target_h"])
        c1, c2 = st.columns(2)
        with c1:
            if H is None:
                st.warning(msg)
            else:
                g2 = compute_geometry(replace(col, bed_height_cm=H))
                _note(f"To keep the water clean for <b>{fu.pretty_duration(D['target_h'])}</b> at the current "
                      f"flow, use about <b>{H:.0f} cm</b> of carbon ({fu.pretty_mass_g(g2.m_c_g)}), compared with "
                      f"{col.bed_height_cm:.0f} cm now.", "good")
        with c2:
            if Qmax is None:
                st.warning(qmsg)
            else:
                _note(f"Alternatively, keep the current {col.bed_height_cm:.0f} cm bed and limit the flow to "
                      f"about <b>{Qmax / 1000:.3g} L/min</b> ({Qmax:.0f} mL/min).", "good")
        hmax = max(col.bed_height_cm * 3, (H or 0) * 1.6, 20.0)
        heights = tuple(np.round(np.linspace(max(col.bed_height_cm * 0.25, 5.0), hmax, 10), 1))
        cost_t = (D["price"], D["fixed"], D["vessel"], D["power"], 0.55)
        with st.spinner("Comparing costs…"):
            df = _cost_curve(pj, thr, heights, cost_t)
        if not df.empty:
            sweet = do.sweet_spot(df, 0.05)
            st.plotly_chart(fig_.cost_figure(df, sweet, D["target_h"]), theme=None, key="cost_fig")
            if sweet is not None:
                r = df.loc[sweet]
                _note(f"<b>Sweet spot:</b> around <b>{r['bed_height_cm']:.0f} cm</b> of carbon: "
                      f"{fu.pretty_duration(r['clean_time_h'])} of clean water, about "
                      f"{r['cost_per_m3']:.3g} per m³. Beyond this, extra carbon cuts cost by less than 5%.")
            show = df.rename(columns={
                "bed_height_cm": "Carbon depth (cm)", "clean_time_h": "Clean time (h)",
                "water_treated_L": "Water treated (L)", "carbon_kg": "Carbon (kg)",
                "utilisation_pct": "Carbon used (%)", "pressure_drop_kPa": "Pressure (kPa)",
                "cost_per_m3": "Cost per m³"})[["Carbon depth (cm)", "Clean time (h)", "Water treated (L)",
                                                "Carbon (kg)", "Carbon used (%)", "Pressure (kPa)", "Cost per m³"]]
            with st.expander("See the numbers"):
                st.dataframe(show.style.format(precision=2), hide_index=True)
        else:
            st.info("No design in this range reached the limit within the simulated time.")
    _nav_buttons(4)


def _min_height_for_target_wrapper(pj, thr, target_h):
    return _min_height(pj, thr, float(target_h))


# ----------------------------------------------------------------------------- step 6: share
def _markdown_summary(A):
    col, p, g = A["col"], A["perf"], A["g"]
    tr = A["trust"]
    lines = ["# Activated carbon filter: summary", "",
             _summary_text(A).replace("**", ""), "",
             "## Design", f"- Carbon bed: {col.diameter_cm:g} cm wide × {col.bed_height_cm:g} cm deep "
             f"({fu.pretty_mass_g(g.m_c_g)} of carbon)",
             f"- Flow: {col.flow_mL_min / 1000:.3g} L/min  ·  contact time {g.EBCT_s / 60:.1f} min",
             f"- Incoming contaminant: {fu.pretty_conc(col.C0_mg_L)}  ·  limit {A['thr'] * 100:.3g}% of incoming",
             "", "## Results"]
    if p.t_b_s:
        lines += [f"- Clean-water time: {fu.pretty_duration(p.t_b_s / 3600)}",
                  f"- Clean water produced: {fu.pretty_volume(p.V_treated_tb_L)}",
                  f"- Carbon needed: {g.m_c_g / (p.V_treated_tb_L / 1000):,.0f} g per 1,000 L",
                  f"- Carbon capacity used at that point: {p.utilisation_pct:.0f}%"]
    lines += ["", "## Reliability", f"- {tr['headline']}"] + [f"- {t}" for _, t in tr["items"]]
    lines += ["", "*All strengths and rates are illustrative unless replaced by measured values. Simulated removal "
              "of one contaminant does not establish drinking-water safety or regulatory compliance.*"]
    return "\n".join(lines)


def _step_share(S, to_expert):
    if not S.get("g_run"):
        return _need_run()
    A = _analysis(S)
    if A is None:
        return
    st.markdown("### Take your results with you")
    c1, c2, c3 = st.columns(3)
    c1.download_button("📝 Plain-English summary (.md)", _markdown_summary(A).encode(), "filter_summary.md",
                       "text/markdown", use_container_width=True)
    c2.download_button("📈 Results table (.csv)", pd.DataFrame(A["ts"]).to_csv(index=False).encode(),
                       "filter_results.csv", "text/csv", use_container_width=True)
    c3.download_button("⚙️ Settings (.json)", to_json(S.col, S.iso, S.kin, S.settings, S.bparams).encode(),
                       "filter_settings.json", "application/json", use_container_width=True)
    st.markdown("### Full technical report (Word and PDF)")
    st.caption("A formal report with equations, assumptions, figures and references, suitable for a project "
               "submission.")
    a, b = st.columns(2)
    title = a.text_input("Report title", "Activated Carbon Adsorption Column: Simulation Report", key="g_title")
    author = b.text_input("Author / group", "", key="g_author")
    if st.button("Build the report", type="primary", key="g_build"):
        with st.spinner("Writing the Word and PDF reports…"):
            meta = rg.default_meta(title, author, "")
            cf = se.closed_form_curves(A["res"].t_s / 60, A["col"], S.bparams)
            blocks, meta = rg.build_blocks(
                meta, A["col"], A["iso"], A["kin"], S.settings, A["g"], A["hyd"], A["res"], A["perf"], A["ts"],
                None, None, S.bparams, cf,
                ["Estimate how long the carbon bed keeps the treated water below the chosen limit.",
                 "Show how design choices (flow, bed depth, contamination) change performance."])
            S["g_report"] = (rg.to_docx(blocks, meta), rg.to_pdf(blocks, meta), meta["sim_id"])
    if S.get("g_report"):
        d, p, sid = S["g_report"]
        x, y = st.columns(2)
        x.download_button("Download Word report", d, f"{sid}.docx",
                          "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                          use_container_width=True)
        y.download_button("Download PDF report", p, f"{sid}.pdf", "application/pdf", use_container_width=True)
    st.markdown("### Want to go deeper?")
    st.markdown("The **Expert lab** has every setting: other adsorption models (Sips, Toth), fitting to your own "
                "experimental data, sensitivity and uncertainty studies, and solver controls. Your current "
                "filter is already loaded there.")
    st.button("🔬 Open the Expert lab", on_click=to_expert, key="to_expert")
    _nav_buttons(5)


# ----------------------------------------------------------------------------- entry point
def render(S, to_expert):
    _init()
    st.markdown("<div class='hero'><h1>Design a carbon filter, step by step</h1>"
                "<p>See how long an activated-carbon filter keeps water clean, what changes that, and how to "
                "size one. No chemistry background needed.</p></div>", unsafe_allow_html=True)
    st.segmented_control("Steps", STEPS, key="g_nav", label_visibility="collapsed", required=True)
    i = _step_index()
    if i == 0:
        _step_learn()
    elif i == 1:
        _step_describe()
    elif i == 2:
        _step_results(S)
    elif i == 3:
        _step_whatif(S)
    elif i == 4:
        _step_design(S)
    else:
        _step_share(S, to_expert)
    st.markdown("<hr><small>Results depend on the stated assumptions. Example strengths and rates are "
                "illustrative, not measurements. Simulated removal of one contaminant does not establish "
                "drinking-water safety or regulatory compliance.</small>", unsafe_allow_html=True)
