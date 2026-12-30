"""ACAC-SIM — Activated Carbon Adsorption Column: Simulation, Modelling and Analysis Platform.

Run with:   streamlit run app.py
"""
from __future__ import annotations

import io
import json
import os
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ai import claude_client, explanation_engine, report_assistant
from core.parameters import (BreakthroughModelParams, ColumnParams, IsothermParams, KineticParams,
                             TransportSettings, from_json, to_json)
from core.validation import (ValidationError, errors, validate_breakthrough_params, validate_column,
                             validate_isotherm, validate_kinetics, validate_transport)
from models import adsorption_equilibrium as eq
from models import adsorption_kinetics as akin
from models import breakthrough as bt
from models.column_geometry import compute_geometry
from models.fluid_dynamics import compute_hydraulics, dispersion
from reports import report_generator as rg
import guided
from simulations import model_comparison as mc
from simulations import parameter_estimation as pe
from simulations import sensitivity_analysis as sa
from simulations import simulation_engine as se
from visualization import animation, breakthrough_plots as bplots, column_diagram, concentration_profiles as cprof
from visualization import dashboards as dash
from visualization.theme import APP_CSS, NAVY, ORANGE, SERIES, TEAL, style

ROOT = Path(__file__).parent
try:  # optional: read ANTHROPIC_API_KEY etc. from a local .env file
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass
st.set_page_config(page_title="ACAC-SIM", page_icon="🧪", layout="wide")


def _ai_enabled() -> bool:
    """The Claude-powered assistant is OFF unless ACACSIM_ENABLE_AI is set to 1/true (env var or Streamlit
    secret). Shared/online deployments leave it off so no API key is needed and no credit can be spent."""
    val = os.environ.get("ACACSIM_ENABLE_AI", "")
    if not val:
        try:
            val = str(st.secrets.get("ACACSIM_ENABLE_AI", ""))
        except Exception:
            val = ""
    return val.strip().lower() in ("1", "true", "yes", "on")


AI_ENABLED = _ai_enabled()

st.markdown(APP_CSS, unsafe_allow_html=True)


# ============================================================ state
def init_state():
    ss = st.session_state
    ss.setdefault("col", ColumnParams())
    ss.setdefault("iso", IsothermParams())
    ss.setdefault("kin", KineticParams())
    ss.setdefault("settings", TransportSettings())
    if "bparams" not in ss:
        ss.bparams = se.consistent_breakthrough_params(ss.col, ss.iso)
    ss.setdefault("threshold", 0.10)
    ss.setdefault("exhaustion", 0.90)
    ss.setdefault("mode", "Educational")
    ss.setdefault("sens", None)
    ss.setdefault("exp", None)
    ss.setdefault("fits", {})
    ss.setdefault("ai_log", [])
    ss.setdefault("widget_gen", 0)


init_state()
S = st.session_state
DEFAULT_COL = ColumnParams()


def wkey(name):
    """Widget key that changes when parameters are replaced externally (forces widgets to re-read)."""
    return f"{name}__{S.widget_gen}"


def refresh_widgets():
    S.widget_gen += 1


def tag(src):
    src = src or "assumed"
    return f'<span class="tag tag-{src}">{src}</span>'


def show_issues(issues):
    for i in issues:
        (st.error if i.level == "error" else st.warning)(f"**{i.field}**: {i.message}")


def num(label, obj, attr, *, min_value=None, max_value=None, step=None, fmt=None, help=None, key_prefix="",
        source_tracking=False):
    v = st.number_input(label, value=float(getattr(obj, attr)), min_value=min_value, max_value=max_value,
                        step=step, format=fmt, help=help, key=wkey(f"{key_prefix}{attr}"))
    if v != getattr(obj, attr):
        setattr(obj, attr, float(v))
        if source_tracking:
            obj.sources[attr] = "user" if v != getattr(DEFAULT_COL, attr) else "assumed"
    return v


def research():
    return S.mode == "Research"


def edu_note(text):
    if not research():
        st.info(text, icon="🎓")


# ============================================================ cached computations
@st.cache_data(show_spinner=False, max_entries=64)
def _run(params_json: str):
    p = from_json(params_json)
    return se.run_transport(p["ColumnParams"], p["IsothermParams"], p["KineticParams"], p["TransportSettings"])


def run_current(col=None, iso=None, kin=None, settings=None):
    col, iso, kin, settings = col or S.col, iso or S.iso, kin or S.kin, settings or S.settings
    return _run(to_json(col, iso, kin, settings))


def safe_result():
    try:
        with st.spinner("Solving the column model…"):
            return run_current(), None
    except ValidationError as e:
        return None, e.issues
    except Exception as e:  # solver failure
        return None, [type("I", (), {"level": "error", "field": "Solver", "message": str(e)})()]


@st.cache_data(show_spinner=False, max_entries=16)
def _sweep(params_json, attr, values, threshold, exhaustion, rule, De, exponent):
    p = from_json(params_json)
    return sa.run_sweep(p["ColumnParams"], p["IsothermParams"], p["KineticParams"], p["TransportSettings"],
                        attr, list(values), threshold, exhaustion, rule, De, exponent)


@st.cache_data(show_spinner=False, max_entries=8)
def _grid(params_json, cells, threshold):
    p = from_json(params_json)
    return sa.grid_convergence(p["ColumnParams"], p["IsothermParams"], p["KineticParams"], p["TransportSettings"],
                               cells, threshold)


@st.cache_data(show_spinner=False, max_entries=8)
def _tol(params_json):
    p = from_json(params_json)
    return sa.tolerance_study(p["ColumnParams"], p["IsothermParams"], p["KineticParams"], p["TransportSettings"])


def q_ref():
    return float(eq.q_eq(S.col.C0_mg_L, S.iso))


def download_df(df, name, label="Download CSV"):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=name, mime="text/csv",
                       key=f"dl_{name}")


def plot(fig, key=None):
    st.plotly_chart(fig, theme=None, key=key)


# ============================================================ sidebar
GUIDED, EXPERT = "🧭 Guided tour", "🔬 Expert lab"
S.setdefault("experience", GUIDED)
st.sidebar.markdown(f"<h2 style='color:{NAVY};margin-bottom:0'>ACAC-SIM</h2>"
                    "<small>Activated Carbon Adsorption Column<br>Simulation · Modelling · Analysis</small>",
                    unsafe_allow_html=True)
st.sidebar.radio("Experience", [GUIDED, EXPERT], key="experience",
                 help="Guided tour: plain-language steps for everyone. Expert lab: every setting and analysis.")
IS_GUIDED = S.experience == GUIDED
_ALL_PAGES = [("Dashboard", "📊"), ("Column Design", "📐"), ("Adsorption Models", "🧲"),
              ("Simulation Laboratory", "🧪"), ("Breakthrough Analysis", "📈"), ("Concentration Profiles", "📉"),
              ("Sensitivity Analysis", "🎛️"), ("Experimental Data", "🔬"), ("Model Comparison", "⚖️"),
              ("AI Research Assistant", "🤖"), ("Report Generator", "📄"), ("User Guide", "📘")]
if not AI_ENABLED:
    _ALL_PAGES = [x for x in _ALL_PAGES if x[0] != "AI Research Assistant"]
PAGES = [n for n, _ in _ALL_PAGES]
ICONS = [i for _, i in _ALL_PAGES]
if not IS_GUIDED:
    S.mode = st.sidebar.radio("Mode", ["Educational", "Research"],
                              index=["Educational", "Research"].index(S.mode), horizontal=True,
                              help="Educational: simplified inputs and explanations. "
                                   "Research: full configuration, solver controls, fitting, diagnostics.")
    page = st.sidebar.radio("Navigation", PAGES, format_func=lambda p: f"{ICONS[PAGES.index(p)]}  {p}",
                            key="nav")
else:
    page = None
st.sidebar.divider()
if not IS_GUIDED:
    st.sidebar.caption(f"**Isotherm:** {S.iso.model} ({S.iso.source}) · **k_LDF:** {S.kin.k_LDF:.3g} 1/s "
                       f"({S.kin.source})")
    st.sidebar.caption(f"**Criterion:** C/C₀ = {S.threshold:.2f}")
with st.sidebar.expander("Save / load parameter set"):
    st.download_button("Download current parameters (JSON)",
                       to_json(S.col, S.iso, S.kin, S.settings, S.bparams).encode(), "acac_parameters.json",
                       "application/json")
    up = st.file_uploader("Load parameters JSON", type=["json"], key="param_upload")
    if up is not None and st.button("Apply loaded parameters"):
        try:
            p = from_json(up.getvalue().decode("utf-8"))
            for k, attr in [("ColumnParams", "col"), ("IsothermParams", "iso"), ("KineticParams", "kin"),
                            ("TransportSettings", "settings"), ("BreakthroughModelParams", "bparams")]:
                if k in p:
                    S[attr] = p[k]
            refresh_widgets()
            st.success("Parameters loaded.")
            st.rerun()
        except Exception as e:
            st.error(f"Could not read file: {e}")
    sets = sorted((ROOT / "data" / "parameter_sets").glob("*.json"))
    if sets:
        choice = st.selectbox("Bundled example sets", [s.name for s in sets])
        if st.button("Load example set"):
            p = from_json((ROOT / "data" / "parameter_sets" / choice).read_text())
            for k, attr in [("ColumnParams", "col"), ("IsothermParams", "iso"), ("KineticParams", "kin"),
                            ("TransportSettings", "settings"), ("BreakthroughModelParams", "bparams")]:
                if k in p:
                    S[attr] = p[k]
            refresh_widgets()
            st.rerun()
st.sidebar.caption("All default values are hypothetical and for illustration only.")

if not IS_GUIDED:
    st.markdown("<div class='acac-banner'><h1>ACAC-SIM · Expert lab</h1><p>Interactive Modelling and Simulation "
                "of Activated Carbon Adsorption Columns</p></div>", unsafe_allow_html=True)


# ============================================================ pages
def page_dashboard():
    st.subheader("Dashboard")
    edu_note("This dashboard summarises the current column and the predicted behaviour. All defaults are "
             "illustrative. Change inputs in **Column Design** and **Adsorption Models**.")
    g = compute_geometry(S.col)
    res, issues = safe_result()
    if issues:
        show_issues(issues)
        return
    perf = se.performance(res, S.col, S.iso, S.threshold, S.exhaustion)
    ts = se.time_series(res, S.col)
    c = st.columns(5)
    c[0].metric("Contaminant", S.col.contaminant_name[:22])
    c[1].metric("Flow rate", f"{S.col.flow_mL_min:.3g} mL/min")
    c[2].metric("Bed height", f"{S.col.bed_height_cm:.3g} cm")
    c[3].metric("Bed volume", f"{g.Vb_m3 * 1e6:.3g} cm³")
    c[4].metric("Carbon mass", f"{g.m_c_g:.3g} g")
    c = st.columns(5)
    c[0].metric("EBCT", f"{g.EBCT_s / 60:.3g} min")
    c[1].metric("Superficial velocity", f"{g.u_s_m_s * 3600:.3g} m/h")
    c[2].metric(f"Breakthrough t (C/C₀={S.threshold:.2f})", dash.fmt_sig(None if perf.t_b_s is None else
                                                                      perf.t_b_s / 3600, 3, "h"))
    c[3].metric(f"Exhaustion t (C/C₀={S.exhaustion:.2f})", dash.fmt_sig(None if perf.t_exh_s is None else
                                                                      perf.t_exh_s / 3600, 3, "h"))
    c[4].metric("Model", f"1-D PDE + {S.iso.model}")
    t_sel = st.slider("Operating time [h]", 0.0, float(res.t_h[-1]),
                      float(min(res.t_h[-1], 0.6 * perf.t_st_s / 3600)), key="dash_t")
    k = int(np.argmin(np.abs(res.t_h - t_sel)))
    c = st.columns(4)
    c[0].metric("Outlet concentration", f"{res.C_out[k]:.3g} mg/L")
    c[1].metric("Instantaneous removal", f"{ts['removal_eff_pct'][k]:.3g} %")
    c[2].metric("Cumulative uptake M_ads", f"{ts['M_ads_mg'][k]:.3g} mg")
    c[3].metric("Mean loading q̄", f"{ts['q_mean_mg_g'][k]:.3g} mg/g")
    a, b = st.columns([1, 2])
    with a:
        plot(column_diagram.column_figure(res, t_sel, S.col.bed_height_cm, S.col.flow_direction == "Downward"),
             "dash_col")
    with b:
        illustrative = S.iso.source != "fitted" and S.kin.source != "fitted"
        plot(bplots.breakthrough_figure(res.t_h, res.C_out / res.C0, S.threshold,
                                        None if perf.t_b_s is None else perf.t_b_s / 3600,
                                        illustrative=illustrative, marker_time_h=t_sel), "dash_bt")
        st.caption(f"Numerical check: mass-balance error {res.mass_balance_rel_error:.1e}; solver: "
                   f"{'converged' if res.success else 'FAILED'}; {res.info['N']} cells; "
                   f"runtime {res.runtime_s:.2f} s.")


def page_column_design():
    st.subheader("Column Design and Hydraulic Calculations")
    st.warning("Default inputs are **hypothetical illustrative values**, not properties of a specific carbon.",
               icon="⚠️")
    col = S.col
    a, b, c = st.columns(3)
    with a:
        st.markdown("**Geometry and flow**")
        num("Column internal diameter D [cm]", col, "diameter_cm", min_value=0.1, step=0.1, source_tracking=True)
        num("Packed-bed height H [cm]", col, "bed_height_cm", min_value=0.5, step=1.0, source_tracking=True)
        num("Water flow rate Q [mL/min]", col, "flow_mL_min", min_value=0.01, step=1.0, source_tracking=True)
        num("Inlet concentration C₀ [mg/L]", col, "C0_mg_L", min_value=0.001, step=5.0, source_tracking=True)
        col.flow_direction = st.selectbox("Flow direction", ["Downward", "Upward"],
                                          index=["Downward", "Upward"].index(col.flow_direction),
                                          key=wkey("flowdir"))
    with b:
        st.markdown("**Packing**")
        num("Bulk density ρ_b [g/cm³]", col, "bulk_density_g_cm3", min_value=0.01, step=0.01, fmt="%.3f",
            source_tracking=True, help="Dry carbon mass per TOTAL packed-bed volume (includes voids).")
        num("Bed porosity ε [–]", col, "porosity", min_value=0.01, max_value=0.99, step=0.01, fmt="%.3f",
            source_tracking=True, help="Inter-particle void fraction.")
        num("Particle diameter d_p [mm]", col, "particle_diameter_mm", min_value=0.01, step=0.1,
            source_tracking=True)
        if research():
            num("Particle (envelope) density ρ_p [g/cm³]", col, "particle_density_g_cm3", min_value=0.01,
                step=0.01, fmt="%.3f", source_tracking=True,
                help="Mass per particle envelope volume (incl. internal pores). Used for consistency check "
                     "ρ_b = (1−ε) ρ_p.")
            num("Sphericity φ [–]", col, "sphericity", min_value=0.05, max_value=1.0, step=0.05,
                source_tracking=True, help="Shape correction in the Ergun equation: d_e = φ d_p.")
    with c:
        st.markdown("**Fluid and contaminant**")
        if research():
            num("Temperature T [°C]", col, "temperature_C", min_value=1.0, max_value=99.0, step=1.0,
                source_tracking=True)
        col.contaminant_name = st.text_input("Contaminant label", col.contaminant_name, key=wkey("cname"))
        st.caption("The label is descriptive only; no real-contaminant properties are attached to it.")
    issues = validate_column(col)
    show_issues(issues)
    if errors(issues):
        return
    g = compute_geometry(col)
    h = compute_hydraulics(col)
    st.markdown("#### Calculated design quantities")
    rows = [(n, s, f"{v:.4g}", u) for n, s, v, u in g.as_table()]
    rows += [("Water density (Kell 1975)", "ρ", f"{h.rho_kg_m3:.5g}", "kg/m³"),
             ("Water viscosity", "μ", f"{h.mu_Pa_s * 1e3:.4g}", "mPa·s"),
             ("Particle Reynolds number ρ u_s d_p / μ", "Re_p", f"{h.Re_p:.3g}", "–"),
             ("Ergun Reynolds number ρ u_s φ d_p / [μ(1−ε)]", "Re_E", f"{h.Re_ergun:.3g}", "–"),
             ("Flow regime (Ergun)", "", h.regime, ""),
             ("Pressure drop, viscous term", "ΔP_v", f"{h.dP_viscous_Pa / 1000:.3g}", "kPa"),
             ("Pressure drop, inertial term", "ΔP_i", f"{h.dP_inertial_Pa / 1000:.3g}", "kPa"),
             ("Total frictional pressure drop (Ergun)", "ΔP", f"{h.dP_Pa / 1000:.3g}", "kPa"),
             ("Equivalent head loss", "ΔP/(ρg)", f"{h.dP_Pa / (h.rho_kg_m3 * 9.80665) * 100:.3g}", "cm H₂O")]
    st.dataframe(pd.DataFrame(rows, columns=["Quantity", "Symbol", "Value", "Unit"]).assign(
        Classification="calculated"), hide_index=True)
    st.markdown("**Input classification:** " + " ".join(f"{k.replace('_', ' ')} {tag(v)}"
                                                       for k, v in col.sources.items()), unsafe_allow_html=True)
    l, r = st.columns(2)
    with l:
        flows = np.linspace(max(col.flow_mL_min * 0.2, 0.1), col.flow_mL_min * 3, 25)
        plot(dash.pressure_drop_vs_flow(col, flows), "dp_flow")
    with r:
        st.markdown("#### Equations used")
        st.latex(r"A=\frac{\pi D^2}{4},\quad V_b=AH,\quad m_c=\rho_bV_b")
        st.latex(r"EBCT=\frac{V_b}{Q},\quad u_s=\frac{Q}{A},\quad u_i=\frac{u_s}{\varepsilon},\quad "
                 r"t_r=\frac{\varepsilon V_b}{Q}")
        st.latex(r"\frac{\Delta P}{L}=\frac{150\mu(1-\varepsilon)^2u_s}{\varepsilon^3(\phi d_p)^2}+"
                 r"\frac{1.75\rho(1-\varepsilon)u_s^2}{\varepsilon^3\phi d_p}")
    with st.expander("Notes on densities, residence time, Ergun and Reynolds number"):
        st.markdown("""
* **Skeletal density** – mass per volume of solid carbon only; **particle (envelope) density ρ_p** – includes
  internal pores; **bulk density ρ_b** – mass per total bed volume, ρ_b = (1−ε)ρ_p. The carbon mass and the
  mass balance use ρ_b.
* **EBCT** = V_b/Q uses the *empty* bed volume. The **nominal residence time** t_r = εV_b/Q is the ideal mean
  time liquid spends in the voids of a fully wetted bed; real residence-time distributions are broadened by
  dispersion, channelling and stagnant zones.
* **Ergun equation**: rigid, randomly packed, uniform particles; Newtonian incompressible fluid; uniform ε;
  negligible wall effects (D/d_p > ~10). Non-spherical granules are handled with d_e = φd_p. Real losses can be
  higher due to packing irregularities, fines, fouling, compaction, wall effects or air binding. Hydrostatic head
  is excluded.
* **Reynolds number**: Re_p = ρu_sd_p/μ (particle Reynolds number used by the Chung–Wen dispersion
  correlation) and Re_E = ρu_sφd_p/[μ(1−ε)] (Ergun's modified Reynolds number; viscous regime for Re_E < ~10).
  Neither is a pipe Reynolds number.
""")


def page_adsorption_models():
    st.subheader("Adsorption Equilibrium and Kinetics")
    st.warning("Isotherm and kinetic parameters are **illustrative**. Real values require measured isotherms "
               "or a traceable literature source for the specific carbon–contaminant pair.", icon="⚠️")
    iso = S.iso
    tab1, tab2, tab3 = st.tabs(["Equilibrium isotherms", "Kinetics (LDF)", "Mass-transfer concepts"])
    with tab1:
        a, b = st.columns([1, 2])
        with a:
            models = eq.ISOTHERM_MODELS
            new = st.selectbox("Isotherm used by the column model", models, index=models.index(iso.model),
                               key=wkey("isomodel"))
            if new != iso.model:
                iso.model = new
            st.markdown("**Langmuir**")
            num("q_max [mg/g]", iso, "q_max", min_value=1e-6, step=5.0, key_prefix="iso_")
            num("K_L [L/mg]", iso, "K_L", min_value=1e-9, step=0.01, fmt="%.4f", key_prefix="iso_")
            st.markdown("**Freundlich**")
            num("K_F [(mg/g)(L/mg)^(1/n)]", iso, "K_F", min_value=1e-9, step=1.0, key_prefix="iso_")
            num("n [–]", iso, "n_F", min_value=0.05, step=0.1, key_prefix="iso_")
            st.markdown("**Linear**")
            num("K_d [L/g]", iso, "K_d", min_value=1e-9, step=0.1, key_prefix="iso_")
            st.markdown("**Sips** (uses q_max above)")
            num("K_S [L/mg]", iso, "K_S", min_value=1e-9, step=0.01, fmt="%.4f", key_prefix="iso_")
            num("n (Sips) [–]", iso, "n_S", min_value=0.2, max_value=10.0, step=0.1, key_prefix="iso_")
            st.markdown("**Toth** (uses q_max above)")
            num("b [(mg/L)^t]", iso, "b_T", min_value=1e-9, step=1.0, key_prefix="iso_")
            num("t (Toth) [–]", iso, "t_T", min_value=0.1, max_value=1.0, step=0.05, key_prefix="iso_")
            st.markdown(f"Source: {tag(iso.source)}", unsafe_allow_html=True)
        with b:
            show_issues(validate_isotherm(iso))
            compare = st.checkbox("Compare all isotherm models", value=True, key="iso_compare")
            lst = [(f"{m}" + (" (selected)" if m == iso.model else ""), replace(iso, model=m))
                   for m in (eq.ISOTHERM_MODELS if compare else [iso.model]) if m != "Linear" or m == iso.model]
            data = S.get("iso_data")
            fig = dash.isotherm_figure(lst, max(S.col.C0_mg_L * 2, 1.0),
                                       data=(data["Ce"], data["qe"]) if data is not None else None,
                                       C0=S.col.C0_mg_L)
            plot(fig, "iso_fig")
            RL = eq.separation_factor(iso, S.col.C0_mg_L)
            st.caption(f"q*(C₀) = {q_ref():.3g} mg/g for the selected model." +
                       (f" Langmuir separation factor R_L = {RL:.3g} (0 < R_L < 1: favourable)." if RL else ""))
        info = eq.MODEL_INFO[iso.model]
        st.markdown(f"#### {iso.model} model")
        st.latex(info["equation"].replace(r"\dfrac", r"\frac"))
        cols = st.columns(5)
        for c_, k in zip(cols, ["physical", "assumptions", "parameters", "applicability", "limitations"]):
            c_.markdown(f"**{k.capitalize()}**  \n{info[k]}")
        st.markdown("#### Fit an isotherm to equilibrium data")
        st.caption("Upload a CSV/Excel file with columns of equilibrium concentration C_e [mg/L] and uptake "
                   "q_e [mg/g], or load the SYNTHETIC demonstration file (generated by the software, not "
                   "measured).")
        u1, u2 = st.columns(2)
        up = u1.file_uploader("Equilibrium data", type=["csv", "xlsx", "xls"], key="iso_up")
        if u2.button("Load SYNTHETIC demo isotherm"):
            S.iso_raw = pd.read_csv(ROOT / "data/example_datasets/SYNTHETIC_demo_isotherm.csv", comment="#")
            S.iso_raw_name = "SYNTHETIC_demo_isotherm.csv (synthetic)"
        if up is not None:
            S.iso_raw = pe.load_table(up, up.name)
            S.iso_raw_name = up.name
        if S.get("iso_raw") is not None:
            df = S.iso_raw
            st.caption(f"Dataset: {S.iso_raw_name}")
            c1, c2, c3 = st.columns(3)
            ce = c1.selectbox("C_e column", df.columns, index=0)
            qe = c2.selectbox("q_e column", df.columns, index=min(1, len(df.columns) - 1))
            fm = c3.selectbox("Model to fit", eq.ISOTHERM_MODELS)
            d = df[[ce, qe]].apply(pd.to_numeric, errors="coerce")
            bad = d.isna().any(axis=1) | (d < 0).any(axis=1)
            if bad.any():
                st.warning(f"Rows {list(d.index[bad])} are missing, non-numeric or negative and are excluded "
                           "from the fit (they remain in the dataset).")
            d = d[~bad]
            if len(d) >= 3 and st.button("Fit isotherm"):
                try:
                    r = eq.fit_isotherm(d[ce].values, d[qe].values, fm)
                    S.iso_fit = r
                    S.iso_data = {"Ce": d[ce].values, "qe": d[qe].values}
                except Exception as e:
                    st.error(f"Fit failed: {e}")
            r = S.get("iso_fit")
            if r:
                st.write({k: f"{v:.4g} ± {r['stderr'][k]:.2g}" for k, v in r["params"].items()},
                         f"RMSE = {r['rmse']:.3g} mg/g, R² = {r['r2']:.4f}")
                if st.button("Use fitted isotherm in the column model"):
                    for k, v in r["params"].items():
                        setattr(iso, k, float(v))
                    iso.model = r["model"]
                    iso.source = "fitted"
                    refresh_widgets()
                    st.rerun()
    with tab2:
        kin = S.kin
        a, b = st.columns([1, 2])
        with a:
            st.latex(r"\frac{\partial q}{\partial t}=k_{LDF}\,(q^*-q)")
            num("k_LDF [1/s]", kin, "k_LDF", min_value=1e-9, step=1e-4, fmt="%.2e", key_prefix="kin_")
            show_issues(validate_kinetics(kin))
            st.markdown(f"Source: {tag(kin.source)}", unsafe_allow_html=True)
            st.markdown("The LDF model states that the rate of uptake is proportional to the distance from "
                        "equilibrium. 1/k_LDF is the characteristic time for a particle to approach "
                        f"equilibrium: currently **{1 / kin.k_LDF / 60:.3g} min**.")
            if research():
                st.markdown("**Optional estimate from an effective diffusivity (Glueckauf)**")
                De = st.number_input("D_e [m²/s]", value=1e-11, format="%.2e", key="De_g")
                kg = akin.glueckauf_kldf(De, S.col.particle_diameter_mm * 1e-3)
                st.caption(f"k_LDF ≈ 15 D_e / R_p² = {kg:.3g} 1/s (requires a measured or literature D_e).")
                if st.button("Use Glueckauf estimate"):
                    kin.k_LDF, kin.source = kg, "calculated"
                    refresh_widgets()
                    st.rerun()
        with b:
            t = np.linspace(0, 5 / kin.k_LDF, 200)
            fig = go.Figure()
            for i, f in enumerate([0.25, 0.5, 1, 2, 4]):
                fig.add_trace(go.Scatter(x=t / 60, y=akin.ldf_uptake_constant_qstar(t, 1, kin.k_LDF * f),
                                         name=f"k = {f:g}×k_LDF", line=dict(color=SERIES[i], width=2.5)))
            fig.update_xaxes(title="Time [min]")
            fig.update_yaxes(title="q / q* [–]")
            plot(style(fig, "LDF uptake of a single particle at constant q* (analytical solution)", 400), "ldf")
            st.caption("Uptake curves for a particle exposed to constant concentration. Changing k_LDF here "
                       "changes the column simulation as well (see Simulation Laboratory).")
        st.markdown("#### Batch kinetic data (pseudo-first / pseudo-second order)")
        st.caption("PFO/PSO are **empirical** batch uptake models. Their rate constants depend on batch "
                   "conditions and are not column mass-transfer coefficients; they are not passed to the "
                   "column model.")
        up = st.file_uploader("Batch uptake data (time [min], q_t [mg/g])", type=["csv", "xlsx"], key="batch_up")
        if up is not None:
            df = pe.load_table(up, up.name)
            c1, c2 = st.columns(2)
            tc = c1.selectbox("time column", df.columns)
            qc = c2.selectbox("q_t column", df.columns, index=min(1, len(df.columns) - 1))
            d = df[[tc, qc]].apply(pd.to_numeric, errors="coerce").dropna()
            fig = go.Figure(go.Scatter(x=d[tc], y=d[qc], mode="markers", name="measured"))
            tt = np.linspace(0, d[tc].max(), 200)
            for m in ("PFO", "PSO"):
                try:
                    r = akin.fit_batch_kinetics(d[tc], d[qc], m)
                    f = akin.pfo if m == "PFO" else akin.pso
                    fig.add_trace(go.Scatter(x=tt, y=f(tt, r["qe"], r["k"]), name=f"{m}: q_e={r['qe']:.3g}, "
                                             f"k={r['k']:.3g}, RMSE={r['rmse']:.3g}"))
                except Exception as e:
                    st.warning(f"{m} fit failed: {e}")
            plot(style(fig, "Batch kinetic fits (empirical)", 380), "batch")
    with tab3:
        st.markdown("""
**1. External film mass transfer** – the contaminant diffuses from the bulk water through a thin boundary layer
around each granule. Its rate rises with liquid velocity and falls with particle size.

**2. Intraparticle diffusion** – molecules then diffuse through the liquid-filled pores (pore diffusion) and/or
along pore walls (surface diffusion). For granular carbon this is often the slowest step.

**3. Adsorption at internal surfaces** – the attachment step itself is usually fast compared with diffusion.

**4. Mass-transfer resistance** – the resistances act in series. The LDF model lumps them into one coefficient
k_LDF; for intraparticle control Glueckauf's result k_LDF ≈ 15D_e/R_p² links it to particle size.

**5. Mass-transfer zone (MTZ)** – because uptake is not instantaneous, the carbon is not saturated in a sharp
step: a zone of partially loaded carbon moves through the bed. The breakthrough curve is the MTZ leaving the
column. A slow rate (small k_LDF), strong dispersion or an unfavourable isotherm widen the MTZ; a favourable
isotherm (Langmuir, Freundlich n>1) tends to sharpen it into a constant-pattern front.
""")


def page_simulation_lab():
    st.subheader("Simulation Laboratory — 1-D transport model")
    st.latex(r"\varepsilon\frac{\partial C}{\partial t}+\rho_b\frac{\partial q}{\partial t}="
             r"D_{ax}\frac{\partial^2 C}{\partial z^2}-u_s\frac{\partial C}{\partial z},\qquad "
             r"\frac{\partial q}{\partial t}=k_{LDF}(q^*-q)")
    edu_note("The column is divided into many thin slices. For each slice the computer solves a mass balance "
             "(what flows in − what flows out − what the carbon takes up). Running it forward in time gives "
             "the concentration everywhere in the bed and at the outlet.")
    s = S.settings
    if research():
        with st.expander("Numerical and dispersion settings", expanded=True):
            a, b, c = st.columns(3)
            with a:
                modes = ["Chung-Wen correlation", "Specified Peclet number", "Specified D_L"]
                s.dispersion_mode = st.selectbox("Axial dispersion", modes, index=modes.index(s.dispersion_mode),
                                                 key=wkey("dmode"))
                if s.dispersion_mode == "Specified Peclet number":
                    num("Bed Peclet number u_i H / D_L", s, "peclet_bed", min_value=0.1, key_prefix="s_")
                if s.dispersion_mode == "Specified D_L":
                    num("D_L [m²/s] (interstitial)", s, "D_L_m2_s", min_value=1e-12, fmt="%.2e", key_prefix="s_")
                d = dispersion(S.col, s)
                st.caption(f"D_L = {d['D_L']:.3g} m²/s, D_ax = εD_L = {d['D_ax']:.3g} m²/s, Pe = {d['Pe']:.3g}")
            with b:
                s.n_cells = int(st.number_input("Axial cells N", 10, 800, int(s.n_cells), step=10, key=wkey("ncell")))
                schemes = ["TVD (van Leer)", "First-order upwind"]
                s.scheme = st.selectbox("Advection scheme", schemes, index=schemes.index(s.scheme), key=wkey("sch"))
                meths = ["BDF", "Radau", "LSODA"]
                s.method = st.selectbox("Time integrator", meths, index=meths.index(s.method), key=wkey("meth"))
                s.rtol = float(st.select_slider("rtol", [1e-4, 1e-5, 1e-6, 1e-7, 1e-8], value=s.rtol, key=wkey("rtol")))
                s.atol = s.rtol * 1e-3
            with c:
                s.auto_horizon = st.checkbox("Automatic horizon (factor × stoichiometric time)", s.auto_horizon,
                                             key=wkey("auto"))
                if s.auto_horizon:
                    num("Horizon factor", s, "horizon_factor", min_value=0.1, max_value=10.0, key_prefix="s_")
                else:
                    num("Simulated time [h]", s, "t_end_h", min_value=0.01, key_prefix="s_")
                s.n_output = int(st.number_input("Output time points", 51, 2001, int(s.n_output), step=50,
                                                 key=wkey("nout")))
                num("Initial liquid conc. C(z,0) [mg/L]", s, "initial_C_mg_L", min_value=0.0, key_prefix="s_")
                num("Initial loading q(z,0) / q*(C₀)", s, "initial_loading_fraction", min_value=0.0,
                    max_value=1.0, step=0.05, key_prefix="s_")
            show_issues(validate_transport(s))
    res, issues = safe_result()
    if issues:
        show_issues(issues)
        return
    perf = se.performance(res, S.col, S.iso, S.threshold, S.exhaustion)
    ts = se.time_series(res, S.col)
    with st.expander("Numerical verification diagnostics", expanded=research()):
        st.dataframe(pd.DataFrame(se.numerical_diagnostics(res), columns=["Check", "Status", "Detail"]),
                     hide_index=True)
        st.caption(f"Solver: {res.info['method']}, {res.nfev} RHS evaluations, {res.njev} Jacobians, "
                   f"{res.runtime_s:.2f} s. Grid and tolerance studies are in **Sensitivity Analysis**.")
    st.markdown("#### Synchronised column animation")
    st.caption("Use ▶ Start / ⏸ Pause / ⏮ Reset and the time slider under the figure. All three panels are "
               "driven by the same frames. Colour legend: pale blue = clean (C/C₀≈0), teal = intermediate, "
               "orange/red = near feed concentration (C/C₀≈1).")
    c1, c2 = st.columns(2)
    speed = c1.select_slider("Playback speed", ["0.25×", "0.5×", "1×", "2×", "4×"], value="1×", key="speed")
    nfr = c2.slider("Number of frames", 20, 120, 60, 10, key="nframes")
    ms = int(150 / float(speed[:-1]))
    plot(animation.animated_column(res, S.col.bed_height_cm, q_ref(), S.col.flow_direction == "Downward",
                                   n_frames=nfr, frame_ms=ms), "anim")
    st.markdown("#### Results at a selected time")
    t_sel = st.slider("Selected time [h]", 0.0, float(res.t_h[-1]), float(res.t_h[-1] / 2), key="lab_t")
    k = int(np.argmin(np.abs(res.t_h - t_sel)))
    m = st.columns(5)
    m[0].metric("Selected time", f"{res.t_h[k]:.3g} h")
    m[1].metric("Outlet C", f"{res.C_out[k]:.3g} mg/L")
    m[2].metric("Removal efficiency", f"{ts['removal_eff_pct'][k]:.3g} %")
    m[3].metric("Mean adsorbed loading", f"{ts['q_mean_mg_g'][k]:.3g} mg/g")
    m[4].metric("Solid inventory", f"{res.M_solid_mg[k]:.3g} mg")
    a, b = st.columns(2)
    with a:
        plot(bplots.breakthrough_figure(res.t_h, res.C_out / res.C0, S.threshold,
                                        None if perf.t_b_s is None else perf.t_b_s / 3600,
                                        marker_time_h=res.t_h[k]), "lab_bt")
    with b:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=res.z_m * 100, y=res.C[k] / res.C0, name="C/C₀ (liquid)",
                                 line=dict(color=NAVY, width=3)))
        fig.add_trace(go.Scatter(x=res.z_m * 100, y=res.q[k] / q_ref(), name="q/q*(C₀) (adsorbed)",
                                 line=dict(color=TEAL, width=3, dash="dash")))
        fig.update_xaxes(title="z from inlet [cm]")
        fig.update_yaxes(title="Normalised value", range=[-0.02, 1.05])
        plot(style(fig, f"Axial profiles at t = {res.t_h[k]:.3g} h", 430), "lab_prof")
    a, b = st.columns(2)
    with a:
        plot(bplots.efficiency_figure(ts, res.t_h[k]), "lab_eff")
    with b:
        plot(bplots.uptake_figure(ts, res.t_h[k]), "lab_upt")
    download_df(pd.DataFrame(ts), "acac_outlet_timeseries.csv", "Download outlet time series (CSV)")


def page_breakthrough():
    st.subheader("Breakthrough Analysis")
    res, issues = safe_result()
    if issues:
        show_issues(issues)
        return
    a, b = st.columns([1, 2])
    with a:
        opts = {"5 %": 0.05, "10 %": 0.10, "50 %": 0.50, "90 %": 0.90, "Custom": None}
        cur = next((k for k, v in opts.items() if v == S.threshold), "Custom")
        sel = st.radio("Breakthrough criterion C_out/C₀", list(opts), index=list(opts).index(cur),
                       horizontal=True, key="thr_radio")
        S.threshold = opts[sel] if opts[sel] else st.number_input("Custom C/C₀", 0.001, 0.999, S.threshold,
                                                                  step=0.01, key="thr_custom")
        S.exhaustion = st.number_input("Exhaustion criterion C/C₀", 0.5, 0.999, S.exhaustion, 0.01, key="exh")
        st.markdown(f"**Selected criterion:** breakthrough when C_out = {S.threshold:.2f} C₀ = "
                    f"{S.threshold * S.col.C0_mg_L:.3g} mg/L")
        st.markdown("##### Closed-form model parameters")
        bp = S.bparams
        if st.button("Make consistent with current isotherm (q₀ = q*(C₀))"):
            S.bparams = se.consistent_breakthrough_params(S.col, S.iso, bp.k_Th_mL_mg_min)
            refresh_widgets()
            st.rerun()
        num("Thomas k_Th [mL/(mg·min)]", bp, "k_Th_mL_mg_min", min_value=1e-9, fmt="%.4f", key_prefix="bp_")
        num("Thomas q₀ [mg/g]", bp, "q0_Th_mg_g", min_value=1e-9, key_prefix="bp_")
        num("Yoon–Nelson k_YN [1/min]", bp, "k_YN_per_min", min_value=1e-9, fmt="%.5f", key_prefix="bp_")
        num("Yoon–Nelson τ [min]", bp, "tau_YN_min", min_value=1e-9, key_prefix="bp_")
        num("Adams–Bohart k_AB [L/(mg·min)]", bp, "k_AB_L_mg_min", min_value=1e-12, fmt="%.2e", key_prefix="bp_")
        num("Adams–Bohart N₀ [mg/L of bed]", bp, "N0_AB_mg_L", min_value=1e-9, key_prefix="bp_")
        num("Adams–Bohart validity limit (C/C₀)", bp, "AB_validity_limit", min_value=0.01, max_value=0.5,
            key_prefix="bp_")
        show_issues(validate_breakthrough_params(bp))
        st.markdown(f"Source: {tag(bp.source)}", unsafe_allow_html=True)
    with b:
        perf = se.performance(res, S.col, S.iso, S.threshold, S.exhaustion)
        show = st.multiselect("Curves", ["Thomas", "Yoon–Nelson", "Adams–Bohart"],
                              default=["Thomas", "Adams–Bohart"], key="bt_show")
        cf = se.closed_form_curves(res.t_s / 60, S.col, S.bparams)
        plot(bplots.breakthrough_figure(res.t_h, res.C_out / res.C0, S.threshold,
                                        None if perf.t_b_s is None else perf.t_b_s / 3600,
                                        extra={f"{k} (closed form)": cf[k] for k in show},
                                        illustrative=S.bparams.source != "fitted"), "bt_main")
        st.caption("Adams–Bohart is drawn only where C/C₀ ≤ its validity limit (initial breakthrough region). "
                   "Thomas and Yoon–Nelson are the same logistic function (k_YN = k_Th·C₀, τ = q₀m/(C₀Q)): "
                   "agreement between them is mathematical, not independent evidence of a mechanism.")
        rows = []
        for f in sorted({0.05, 0.10, 0.50, 0.90, S.threshold}):
            r = {"C/C₀": f, "1-D PDE [h]": bt.threshold_time_from_curve(res.t_h, res.C_out / res.C0, f)}
            for k, v in se.closed_form_threshold_times(f, S.col, S.bparams).items():
                r[f"{k} [h]"] = None if v is None else v / 60
            rows.append(r)
        df = pd.DataFrame(rows)
        st.markdown("**Threshold-crossing times** (blank = not reached within the simulation, or outside the "
                    "model's range of validity)")
        st.dataframe(df.style.format(precision=3, na_rep="—"), hide_index=True)
    st.markdown("#### Performance analysis")
    perf = se.performance(res, S.col, S.iso, S.threshold, S.exhaustion)
    ts = se.time_series(res, S.col)
    rows = [("Breakthrough time t_b", perf.t_b_s and perf.t_b_s / 3600, "h"),
            ("Exhaustion time", perf.t_exh_s and perf.t_exh_s / 3600, "h"),
            ("Stoichiometric time t_st", perf.t_st_s / 3600, "h"),
            ("Treated volume at t_b, V = Q t_b", perf.V_treated_tb_L, "L"),
            ("Net removal at t_b, M_ads = Q∫(C₀−C_out)dt", perf.M_ads_tb_mg, "mg"),
            ("Dynamic (working) capacity q_dyn = M_ads(t_b)/m_c", perf.q_dyn_mg_g, "mg/g"),
            ("Equilibrium capacity at feed q*(C₀)", perf.q_star_C0, "mg/g"),
            ("Bed utilisation at t_b = solid inventory/(m_c q*(C₀))", perf.utilisation_pct, "%"),
            ("Length of unused bed LUB = H(1 − t_b/t_st)", perf.LUB_cm, "cm"),
            ("Cumulative removal at end of run", perf.final["cumulative_removal_pct"], "%")]
    st.dataframe(pd.DataFrame([(a_, dash.fmt_sig(b_, 3), c_) for a_, b_, c_ in rows],
                              columns=["Indicator", "Value", "Unit"]).assign(Classification="calculated"),
                 hide_index=True)
    st.caption("q_dyn is a working capacity at the stated criterion and differs from the equilibrium saturation "
               "capacity q*(C₀). M_ads includes contaminant held in the pore/void liquid; the solid inventory is "
               "reported separately on the uptake plot.")
    a, b = st.columns(2)
    with a:
        plot(bplots.efficiency_figure(ts), "bt_eff")
    with b:
        plot(bplots.uptake_figure(ts), "bt_upt")
    out = pd.DataFrame({"time_h": res.t_h, "PDE_C_over_C0": res.C_out / res.C0,
                        **{f"{k}_C_over_C0": v for k, v in cf.items()}})
    download_df(out, "acac_breakthrough_curves.csv", "Download breakthrough curves (CSV)")


def page_profiles():
    st.subheader("Concentration Profiles C(z,t) and q(z,t)")
    res, issues = safe_result()
    if issues:
        show_issues(issues)
        return
    default = [round(x, 2) for x in np.linspace(0, res.t_h[-1], 7)[1:-1]]
    txt = st.text_input("Times to display [h] (comma separated)", ", ".join(f"{x:g}" for x in default),
                        key="prof_times")
    try:
        times = [float(x) for x in re.split(r"[,\s;]+", txt.strip()) if x]
    except ValueError:
        st.error("Times must be numbers separated by commas.")
        return
    times = [t for t in times if 0 <= t <= res.t_h[-1]]
    norm = st.checkbox("Normalise q by q*(C₀)", True, key="prof_norm")
    a, b = st.columns(2)
    with a:
        plot(cprof.profile_figure(res, times, "C"), "pC")
    with b:
        plot(cprof.profile_figure(res, times, "q", q_ref() if norm else None), "pq")
    st.caption("Solid lines: liquid-phase concentration (mg/L in the pore water, normalised by C₀). Dashed: "
               "adsorbed loading on the carbon (mg/g). Because uptake is rate-limited, q lags behind C.")
    a, b = st.columns(2)
    with a:
        plot(cprof.spacetime_figure(res, "C"), "stC")
    with b:
        plot(cprof.spacetime_figure(res, "q", q_ref()), "stq")
    idx = [int(np.argmin(np.abs(res.t_h - t))) for t in times]
    df = pd.DataFrame({"z_cm": res.z_m * 100,
                       **{f"C_mg_L_t={res.t_h[k]:.3g}h": res.C[k] for k in idx},
                       **{f"q_mg_g_t={res.t_h[k]:.3g}h": res.q[k] for k in idx}})
    download_df(df, "acac_profiles.csv", "Download profiles (CSV)")


def page_sensitivity():
    st.subheader("Sensitivity Analysis Laboratory")
    edu_note("Each curve is a complete, independent solution of the column model. The trends you see are "
             "calculated, not imposed.")
    a, b = st.columns([1, 2])
    choices = list(sa.SWEEP_PARAMETERS) if research() else list(sa.SWEEP_PARAMETERS)[:3]
    with a:
        label = st.selectbox("Parameter to vary", choices, key="sw_par")
        attr = sa.SWEEP_PARAMETERS[label]
        presets = {"flow_mL_min": "10, 20, 30, 40, 50", "bed_height_cm": "5, 10, 15, 20, 25",
                   "C0_mg_L": "10, 25, 50, 75, 100", "particle_diameter_mm": "0.5, 0.75, 1.0, 1.5, 2.0"}
        txt = st.text_input("Values", presets[attr], key=f"sw_vals_{attr}")
        rule, De, expo = None, None, 2.0
        if attr == "particle_diameter_mm":
            rules = ["Constant k_LDF (no size dependence assumed)", "Glueckauf: k_LDF = 15 D_e / R_p² (user D_e)",
                     "User power law: k_LDF ∝ d_p^(-n)"]
            rule = st.radio("k_LDF vs particle size relationship", rules, key="sw_rule")
            if rule.startswith("Glueckauf"):
                De = st.number_input("Effective diffusivity D_e [m²/s]", value=1e-11, format="%.2e", key="sw_De")
            if rule.startswith("User"):
                expo = st.number_input("Exponent n", value=2.0, step=0.5, key="sw_n")
            st.caption("Hydraulic resistance (Ergun) and dispersion (Chung–Wen) change with d_p through their "
                       "identified correlations. k_LDF changes only through the relationship selected above.")
        run = st.button("Run sensitivity study", type="primary")
    try:
        values = tuple(float(x) for x in re.split(r"[,\s;]+", txt.strip()) if x)
    except ValueError:
        st.error("Values must be numbers separated by commas.")
        return
    if run:
        try:
            with st.spinner(f"Solving {len(values)} cases…"):
                df, curves = _sweep(to_json(S.col, S.iso, S.kin, S.settings), attr, values, S.threshold,
                                    S.exhaustion, rule, De, expo)
            S.sens = (label, df, curves, getattr(S.col, attr))
        except ValidationError as e:
            show_issues(e.issues)
    if S.sens and S.sens[0] == label:
        label, df, curves, base = S.sens
        with b:
            plot(bplots.overlay_figure(curves, label, S.threshold), "sw_overlay")
        st.markdown(f"**Comparative table** (baseline = {base:g}; Δ columns relative to baseline where present)")
        disp = df.copy()
        key = [c for c in df.columns if c.startswith("t_b(")][0]
        if base in set(df["value"]):
            bref = df.loc[df["value"] == base, key].iloc[0]
            if bref:
                disp[f"Δ{key} vs baseline [%]"] = (df[key] - bref) / bref * 100
        st.dataframe(disp.style.format(precision=3, na_rep="not reached"), hide_index=True)
        download_df(disp, f"acac_sensitivity_{attr}.csv")
        ycol = st.selectbox("Indicator to plot vs parameter", [c for c in df.columns if c not in ("value", "solver_ok")],
                            index=list(df.columns).index(key) - 1, key="sw_ind")
        fig = go.Figure(go.Scatter(x=df["value"], y=df[ycol], mode="lines+markers", line=dict(color=NAVY, width=3)))
        fig.update_xaxes(title=label)
        fig.update_yaxes(title=ycol)
        plot(style(fig, f"{ycol} vs {label}", 380), "sw_ind_fig")
        st.download_button("Download overlay curves (CSV)", curves.to_csv(index=False).encode(),
                           f"acac_sensitivity_curves_{attr}.csv", "text/csv")
    if research():
        st.markdown("### Numerical verification studies")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Grid independence**")
            cells = st.text_input("Cell counts", "20, 40, 80, 160", key="gc_cells")
            if st.button("Run grid study"):
                cl = tuple(int(x) for x in re.split(r"[,\s;]+", cells.strip()) if x)
                S.grid = _grid(to_json(S.col, S.iso, S.kin, S.settings), cl, S.threshold)
            if S.get("grid") is not None:
                st.dataframe(S.grid.style.format(precision=4, na_rep="—"), hide_index=True)
        with c2:
            st.markdown("**Solver tolerance study**")
            if st.button("Run tolerance study"):
                S.tol = _tol(to_json(S.col, S.iso, S.kin, S.settings))
            if S.get("tol") is not None:
                st.dataframe(S.tol.style.format(precision=4, na_rep="—"), hide_index=True)
        st.markdown("**Uncertainty propagation (Monte Carlo)**")
        cols = st.columns(5)
        cap = eq.CAPACITY_PARAM[S.iso.model]
        sds = {"k_LDF": cols[0].number_input("SD k_LDF [%]", 0.0, 100.0, 20.0, key="mc1") / 100,
               cap: cols[1].number_input(f"SD {cap} [%]", 0.0, 100.0, 10.0, key="mc2") / 100,
               "porosity": cols[2].number_input("SD ε [%]", 0.0, 50.0, 5.0, key="mc3") / 100,
               "flow_mL_min": cols[3].number_input("SD Q [%]", 0.0, 50.0, 5.0, key="mc4") / 100}
        n = cols[4].number_input("Samples", 10, 300, 40, step=10, key="mc5")
        if st.button("Run uncertainty propagation"):
            with st.spinner("Sampling…"):
                S.mc = sa.monte_carlo(S.col, S.iso, S.kin, S.settings, sds, int(n), S.threshold)
        if S.get("mc") is not None and len(S.mc):
            x = S.mc
            p5, p50, p95 = np.percentile(x, [5, 50, 95])
            st.write(f"t_b (C/C₀ = {S.threshold:.2f}): median {p50:.3g} h, 90 % interval [{p5:.3g}, {p95:.3g}] h "
                     f"from {len(x)} successful samples (normal relative errors, independent parameters, "
                     "40 cells).")
            fig = go.Figure(go.Histogram(x=x, nbinsx=20, marker_color=TEAL))
            fig.update_xaxes(title="Breakthrough time [h]")
            plot(style(fig, "Distribution of predicted breakthrough time", 330), "mc_hist")


def page_experimental():
    st.subheader("Experimental Data Integration")
    st.caption("Minimum columns: time, inlet concentration, outlet concentration. Optional: flow rate, "
               "temperature, bed height, pH, pressure, replicate number.")
    a, b = st.columns(2)
    up = a.file_uploader("Upload breakthrough data (CSV or Excel)", type=["csv", "xlsx", "xls"], key="exp_up")
    if b.button("Load SYNTHETIC demonstration dataset"):
        S.exp = {"df": pd.read_csv(ROOT / "data/example_datasets/SYNTHETIC_demo_breakthrough.csv", comment="#"),
                 "name": "SYNTHETIC_demo_breakthrough.csv", "synthetic": True}
        S.fits = {}
    b.caption("The demonstration dataset was generated by this software's own model plus noise. It is labelled "
              "synthetic everywhere and must never be reported as an experimental observation.")
    if up is not None and (S.exp is None or S.exp.get("name") != up.name):
        try:
            S.exp = {"df": pe.load_table(up, up.name), "name": up.name, "synthetic": False}
            S.fits = {}
        except Exception as e:
            st.error(f"Could not read file: {e}")
    if S.exp is None:
        st.info("Upload a dataset or load the synthetic demonstration file.")
        return
    df = S.exp["df"]
    kind = "SYNTHETIC (software-generated)" if S.exp["synthetic"] else "uploaded measurements"
    st.markdown(f"**Dataset:** {S.exp['name']} — {kind}; {len(df)} rows")
    cols = list(df.columns)

    def guess(words, default):
        norm = [re.sub(r"[^a-z0-9]", "", c.lower()) for c in cols]
        for w in words:
            for i, c in enumerate(norm):
                if w in c:
                    return i
        return default

    c = st.columns(4)
    tcol = c[0].selectbox("Time column", cols, index=guess(["time"], 0))
    tunit_guess = next((u for u in ("min", "h", "s") if cols[guess(["time"], 0)].lower().endswith(u)), "min")
    tunit = c[1].selectbox("Time unit", ["min", "h", "s"], index=["min", "h", "s"].index(tunit_guess))
    cin = c[2].selectbox("Inlet concentration column", cols,
                         index=guess(["cin", "inlet", "c0", "feed", "influent"], min(1, len(cols) - 1)))
    cout = c[3].selectbox("Outlet concentration column", cols,
                          index=guess(["cout", "outlet", "effluent", "ct"], min(2, len(cols) - 1)))
    issues = pe.validate_dataset(df, tcol, cin, cout)
    st.markdown("#### Data validation")
    if not issues:
        st.success("No issues detected.")
    flagged = set()
    for i in issues:
        st.warning(f"**{i.kind}** — {i.message}" + (f" Rows: {i.rows[:30]}{'…' if len(i.rows) > 30 else ''}"
                                                    if i.rows else ""))
        flagged |= set(i.rows)
    st.caption("Nothing is deleted automatically. Rows with non-numeric or missing values cannot be used in fits "
               "and are skipped; choose below which flagged rows to exclude.")
    excl = st.multiselect("Rows to exclude from analysis (by index)", list(df.index),
                          default=[], key="exp_excl", help=f"Flagged rows: {sorted(flagged)[:50]}")
    edited = st.data_editor(df, key="exp_editor", num_rows="fixed", height=230)
    d, C0 = pe.prepare(edited, tcol, cin, cout, tunit, excl, sort=True)
    st.caption(f"Rows used: {len(d)} of {len(df)} (sorted by time). Mean inlet concentration C₀ = {C0:.4g} mg/L "
               "(measured).")
    st.markdown("#### Parameter estimation (nonlinear least squares)")
    g = compute_geometry(S.col)
    st.caption(f"Column geometry from Column Design is used: m_c = {g.m_c_g:.3g} g, Q = {S.col.flow_mL_min:g} mL/min, "
               f"H = {S.col.bed_height_cm:g} cm. Make sure it matches the experiment.")
    opts = ["Thomas", "Yoon–Nelson", "Adams–Bohart"] + (["1-D PDE (k_LDF)", "1-D PDE (k_LDF + capacity)"]
                                                        if research() else [])
    chosen = st.multiselect("Models to fit", opts, default=["Thomas", "Yoon–Nelson"], key="exp_models")
    if st.button("Fit selected models", type="primary"):
        fits = {}
        Q = S.col.flow_mL_min / 1000
        with st.spinner("Fitting…"):
            for m in chosen:
                try:
                    if m == "Thomas":
                        fits[m] = pe.fit_thomas(d.t_min, d.y, g.m_c_g, Q, C0)
                    elif m == "Yoon–Nelson":
                        fits[m] = pe.fit_yoon_nelson(d.t_min, d.y)
                    elif m == "Adams–Bohart":
                        fits[m] = pe.fit_adams_bohart(d.t_min, d.y, S.col.bed_height_cm, g.u_s_m_s * 6000, C0,
                                                      S.bparams.AB_validity_limit)
                    else:
                        colm = replace(S.col, C0_mg_L=C0)
                        fits[m] = pe.fit_transport_model(d.t_min, d.y, colm, S.iso, S.kin, S.settings,
                                                         fit_qmax="capacity" in m)
                except Exception as e:
                    fits[m] = {"success": False, "message": str(e)}
        S.fits = {"fits": fits, "C0": C0, "data": d}
    if S.fits:
        fits, C0f, dd = S.fits["fits"], S.fits["C0"], S.fits["data"]
        rows = []
        tdense = np.linspace(0, dd.t_min.max() * 1.05, 400)
        curves = {}
        Q = S.col.flow_mL_min / 1000
        for name, f in fits.items():
            if not f.get("success"):
                rows.append({"Model": name, "Converged": False, "Message": f.get("message", "")})
                continue
            p = f["params"]
            rows.append({"Model": name, "Converged": True,
                         **{f"{k} [{f['units'][k]}]": f"{v:.4g} ± {f['stderr'][k]:.2g}" for k, v in p.items()},
                         **{k: round(v, 5) if isinstance(v, float) else v for k, v in f["metrics"].items()}})
            if name == "Thomas":
                yd = bt.thomas(tdense, p["k_Th"], p["q0"], g.m_c_g, Q, C0f)
                res_t = dd.t_min
            elif name == "Yoon–Nelson":
                yd = bt.yoon_nelson(tdense, p["k_YN"], p["tau"])
                res_t = dd.t_min
            elif name == "Adams–Bohart":
                yd = bt.adams_bohart(tdense, p["k_AB"], p["N0"], S.col.bed_height_cm, g.u_s_m_s * 6000, C0f,
                                     limit=S.bparams.AB_validity_limit)
                res_t = dd.t_min[(dd.y > 0) & (dd.y <= S.bparams.AB_validity_limit)]
            else:
                yd = np.interp(tdense, dd.t_min, dd.y - f["residuals"])
                res_t = dd.t_min
            curves[name] = (yd, (res_t, f["residuals"]))
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("Goodness of fit (RMSE, MAE, R², AIC) describes agreement with THESE data only; it is not "
                   "independent predictive validation. Standard errors are from the linearised covariance "
                   "matrix and assume independent, normally distributed errors.")
        if "Thomas" in fits and "Yoon–Nelson" in fits:
            st.info("Thomas and Yoon–Nelson are algebraically equivalent; their identical fits do not provide "
                    "two independent confirmations.")
        plot(bplots.experimental_fit_figure(dd.t_min, dd.y, curves, tdense,
                                            "Measured data vs fitted models" if not S.exp["synthetic"] else
                                            "SYNTHETIC demo data vs fitted models"), "exp_fit")
        st.markdown("##### Apply fitted parameters")
        cA, cB = st.columns(2)
        if "Thomas" in fits and fits["Thomas"].get("success") and cA.button("Use Thomas/Yoon–Nelson fit in "
                                                                           "Breakthrough Analysis"):
            p = fits["Thomas"]["params"]
            yn = bt.thomas_to_yoon_nelson(p["k_Th"], p["q0"], g.m_c_g, Q, C0f)
            S.bparams = replace(S.bparams, k_Th_mL_mg_min=p["k_Th"] * 1000, q0_Th_mg_g=p["q0"],
                                k_YN_per_min=yn["k_YN"], tau_YN_min=yn["tau"], source="fitted")
            refresh_widgets()
            st.success("Applied.")
        pde = next((k for k in fits if k.startswith("1-D") and fits[k].get("success")), None)
        if pde and cB.button("Use PDE fit (k_LDF, capacity) in the column model"):
            p = fits[pde]["params"]
            S.kin = KineticParams(k_LDF=p["k_LDF"], source="fitted")
            for k, v in p.items():
                if k != "k_LDF":
                    setattr(S.iso, k, v)
                    S.iso.source = "fitted"
            S.col.C0_mg_L = C0f
            S.col.sources["C0_mg_L"] = "measured"
            refresh_widgets()
            st.success("Applied: k_LDF (fitted), capacity (fitted if selected), C₀ (measured).")
        out = dd[["t_min", "C_in", "C_out", "y"]].copy()
        for name, (yd, _) in curves.items():
            out[f"{name}_fit"] = np.interp(out.t_min, tdense, np.nan_to_num(yd, nan=np.nan))
        download_df(out, "acac_fit_results.csv", "Download data and fitted values (CSV)")


def page_model_comparison():
    st.subheader("Model Comparison")
    st.markdown("Compares the mechanistic 1-D transport model with the closed-form breakthrough equations using "
                "the parameters currently set in **Breakthrough Analysis**.")
    res, issues = safe_result()
    if issues:
        show_issues(issues)
        return
    table, curves = mc.compare(res, S.col, S.bparams)
    fig = go.Figure()
    for i, c in enumerate([c for c in curves.columns if c != "time_h"]):
        fig.add_trace(go.Scatter(x=curves.time_h, y=curves[c], name=c,
                                 line=dict(color=SERIES[i % len(SERIES)], width=3 if i == 0 else 2,
                                           dash="solid" if i == 0 else "dash")))
    fig.add_hline(y=S.threshold, line=dict(color=ORANGE, dash="dot"))
    fig.update_xaxes(title="Time [h]")
    fig.update_yaxes(title="C/C₀", range=[-0.02, 1.05])
    plot(style(fig, "Model comparison" + ("" if S.bparams.source == "fitted" else
                                          " (illustrative parameters)"), 450), "mc_fig")
    st.dataframe(table.style.format(precision=3, na_rep="—"), hide_index=True)
    st.markdown("""
**How to read this comparison**
* Thomas and Yoon–Nelson are the same logistic function, and Adams–Bohart is its low-concentration limit. Their
  agreement is guaranteed by mathematics and is **not** evidence that any particular mechanism controls the
  process.
* The 1-D model resolves dispersion, isotherm curvature and rate-limited uptake separately; the closed-form models
  lump them into one or two parameters. Agreement with data does not prove a mechanism — independent experiments
  (e.g. different flow rates or bed heights predicted with one parameter set) are required for validation.
""")
    if S.fits and S.fits.get("fits"):
        st.markdown("#### Fitted-model statistics (current dataset)")
        st.dataframe(mc.compare_fits(S.fits["data"].t_min, S.fits["data"].y, S.fits["fits"]), hide_index=True)
    download_df(curves, "acac_model_comparison.csv")


def _ai_context(res, perf, extra=None):
    return explanation_engine.build_context(S.col, S.iso, S.kin, S.settings, compute_geometry(S.col),
                                            compute_hydraulics(S.col), res, perf,
                                            "undergraduate" if not research() else "researcher", extra)


def page_ai():
    st.subheader("AI Research Assistant (optional, powered by Claude)")
    st.caption("The AI explains results produced by the deterministic numerical engine. It does not run or change "
               "simulations. Outputs are drafts and must be checked.")
    ok = claude_client.sdk_available() and claude_client.is_configured()
    if not ok:
        st.warning("AI assistance is currently unavailable: " +
                   ("the 'anthropic' package is not installed." if not claude_client.sdk_available() else
                    "no ANTHROPIC_API_KEY found in the environment or .streamlit/secrets.toml.") +
                   " All simulation features continue to work normally.", icon="🔌")
    a, b = st.columns([1, 2])
    with a:
        task = st.selectbox("Assistant function", list(explanation_engine.TASKS), key="ai_task")
        models = claude_client.list_models() if ok else []
        default = claude_client.configured_model()
        model = st.selectbox("Model ID", models, index=models.index(default) if default in models else 0) \
            if models else st.text_input("Model ID (from configuration)", default, key="ai_model")
        extra = None
        q = ""
        if task == "Explain this equation":
            eqn = st.selectbox("Equation", [n for n, _ in rg.EQUATIONS], key="ai_eq")
            st.latex(dict(rg.EQUATIONS)[eqn])
            extra = {"equation_name": eqn, "equation_latex": dict(rg.EQUATIONS)[eqn]}
        if task == "Compare simulations":
            if S.sens:
                label, df, _, base = S.sens
                extra = {"comparison_parameter": label, "baseline_value": base,
                         "results_table": json.loads(df.to_json(orient="records"))}
                st.caption(f"Uses the latest sensitivity study ({label}).")
            else:
                st.info("Run a sensitivity study first; its results are sent as the comparison context.")
        q = st.text_area("Your question", "Why does my breakthrough curve shift when I increase the flow rate?"
                         if task == "Explain my results" else "", key="ai_q")
        send = st.button("Ask Claude", type="primary", disabled=not ok)
    with b:
        res, issues = safe_result()
        perf = se.performance(res, S.col, S.iso, S.threshold, S.exhaustion) if res is not None else None
        ctx = _ai_context(res, perf, extra)
        with st.expander("Structured JSON context sent to Claude (no API key or personal data)"):
            st.json(ctx, expanded=False)
        if send:
            with st.spinner("Waiting for Claude…"):
                r = explanation_engine.run_task(task, ctx, q, model=model)
            if r.ok:
                S.ai_log.insert(0, (task, q, r.text, r.model))
            else:
                st.error(f"AI assistance temporarily unavailable ({r.error}). The simulator is unaffected.")
        for t_, q_, a_, m_ in S.ai_log[:5]:
            st.markdown(f"**{t_}** — _{q_ or 'no question'}_  \n<small>AI-generated by {m_}; verify before use.</small>",
                        unsafe_allow_html=True)
            st.markdown(a_)
            st.divider()


def page_report():
    st.subheader("Report Generator")
    res, issues = safe_result()
    if issues:
        show_issues(issues)
        return
    a, b = st.columns(2)
    title = a.text_input("Project title", "Water Treatment Using an Activated Carbon Adsorption Column")
    author = a.text_input("Researcher(s)", "")
    inst = a.text_input("Institution", "")
    objectives = b.text_area("Objectives (one per line)",
                             "Calculate column design and hydraulic parameters.\n"
                             "Predict the breakthrough curve and axial concentration profiles.\n"
                             "Evaluate removal efficiency, dynamic capacity and bed utilisation.\n"
                             "Investigate the influence of operating conditions.")
    inc_sens = b.checkbox("Include latest sensitivity study", value=S.sens is not None, disabled=S.sens is None)
    inc_cf = b.checkbox("Include closed-form model curves", value=True)
    inc_ai = AI_ENABLED and b.checkbox("Include AI-generated discussion draft (clearly labelled)", value=False,
                                       disabled=not (claude_client.sdk_available() and claude_client.is_configured()))
    perf = se.performance(res, S.col, S.iso, S.threshold, S.exhaustion)
    ts = se.time_series(res, S.col)
    if st.button("Generate report", type="primary"):
        ai_text = None
        if inc_ai:
            with st.spinner("Requesting AI discussion draft…"):
                ai_text, err = report_assistant.draft_discussion(_ai_context(res, perf))
            if err:
                st.warning(f"AI draft unavailable ({err}); report generated without it.")
        cf = se.closed_form_curves(res.t_s / 60, S.col, S.bparams) if inc_cf else None
        sens = (S.sens[0], S.sens[1], S.sens[2]) if (inc_sens and S.sens) else None
        meta = rg.default_meta(title, author, inst)
        with st.spinner("Building DOCX and PDF…"):
            blocks, meta = rg.build_blocks(meta, S.col, S.iso, S.kin, S.settings, compute_geometry(S.col),
                                           compute_hydraulics(S.col), res, perf, ts, sens, ai_text, S.bparams, cf,
                                           [o for o in objectives.splitlines() if o.strip()])
            S.report = (rg.to_docx(blocks, meta), rg.to_pdf(blocks, meta), meta["sim_id"])
    if S.get("report"):
        docx_b, pdf_b, sid = S.report
        c1, c2 = st.columns(2)
        c1.download_button("Download Word report (.docx)", docx_b, f"{sid}.docx",
                           "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        c2.download_button("Download PDF report", pdf_b, f"{sid}.pdf", "application/pdf")
    st.markdown("#### Individual exports")
    c = st.columns(4)
    c[0].download_button("Breakthrough figure (PNG)",
                         dash.mpl_breakthrough(res, S.threshold, perf.t_b_s and perf.t_b_s / 3600),
                         "breakthrough.png", "image/png")
    c[1].download_button("Profiles figure (PNG)",
                         dash.mpl_profiles(res, list(np.linspace(0, res.t_h[-1], 6)[1:]), q_ref()),
                         "profiles.png", "image/png")
    c[2].download_button("Outlet time series (CSV)", pd.DataFrame(ts).to_csv(index=False).encode(),
                         "timeseries.csv", "text/csv")
    full = pd.DataFrame(res.C, columns=[f"z={z * 100:.3g}cm" for z in res.z_m]).assign(time_h=res.t_h)
    c[3].download_button("Full C(z,t) field (CSV)", full.to_csv(index=False).encode(), "C_field.csv", "text/csv")
    st.caption("Interactive Plotly figures can also be saved as PNG from the camera icon on each chart.")


def page_guide():
    st.subheader("User Guide")
    text = (ROOT / "documentation" / "USER_GUIDE.md").read_text(encoding="utf-8")
    parts = re.split(r"\n(?=## Module)", text)
    st.markdown(parts[0])
    for p in parts[1:]:
        head, _, body = p.partition("\n")
        with st.expander(head.replace("## ", ""), expanded=False):
            st.markdown(body)
            if head.startswith("## Module 12"):
                worked_examples()


def worked_examples():
    st.markdown("---\n### Worked examples (computed live with ACAC-SIM; illustrative data)")
    col = ColumnParams()
    g = compute_geometry(col)
    h = compute_hydraulics(col)
    st.markdown(f"""
**Example 1 – Column design.** D = 2.5 cm, H = 15 cm, Q = 20 mL/min, ρ_b = 0.40 g/cm³, ε = 0.40.
* A = π(2.5)²/4 = **{g.A_m2 * 1e4:.3f} cm²**
* V_b = A·H = **{g.Vb_m3 * 1e6:.2f} cm³** ; m_c = ρ_b·V_b = **{g.m_c_g:.2f} g**
* EBCT = V_b/Q = {g.Vb_m3 * 1e6:.2f}/20 = **{g.EBCT_s / 60:.3f} min** ; u_s = Q/A = **{g.u_s_m_s * 6000:.3f} cm/min**
* t_r = εV_b/Q = **{g.t_r_s / 60:.3f} min** ; Ergun ΔP (φ = 0.8, d_p = 1 mm, 25 °C) = **{h.dP_Pa:.0f} Pa**
""")
    iso = IsothermParams()
    qs = float(eq.q_eq(50, iso))
    tst = se.stoichiometric_time_s(col, iso)
    st.markdown(f"""
**Example 2 – Langmuir capacity and stoichiometric time.** q_max = 100 mg/g, K_L = 0.1 L/mg, C₀ = 50 mg/L.
* q*(C₀) = 100·0.1·50/(1 + 0.1·50) = **{qs:.2f} mg/g**
* Capacity of the bed: m_c·q* = {g.m_c_g:.2f}·{qs:.2f} = **{g.m_c_g * qs:.0f} mg**; plus pore liquid
  εV_bC₀ = **{0.4 * g.Vb_m3 * 1e3 * 50:.2f} mg**
* Feed rate Q·C₀ = 0.020 L/min·50 mg/L = 1.0 mg/min → t_st = **{tst / 3600:.2f} h**
""")
    tb = bt.thomas_threshold_time(0.1, 0.2e-3, qs, g.m_c_g, 0.02, 50)
    st.markdown(f"""
**Example 3 – Thomas breakthrough time.** k_Th = 0.20 mL/(mg·min) = 2.0×10⁻⁴ L/(mg·min), q₀ = {qs:.2f} mg/g.
Setting C/C₀ = 0.10 in the Thomas equation gives t = [q₀m/Q − ln(1/0.1 − 1)/k_Th]/C₀
= [{qs * g.m_c_g / 0.02:.0f} − {np.log(9) / 2e-4:.0f}]/50 = **{tb:.0f} min ({tb / 60:.1f} h)**.
Equivalent Yoon–Nelson parameters: k_YN = k_Th·C₀ = 0.010 min⁻¹, τ = q₀m/(C₀Q) = {qs * g.m_c_g / 1.0:.0f} min.
""")


DISPATCH = {"Dashboard": page_dashboard, "Column Design": page_column_design,
            "Adsorption Models": page_adsorption_models, "Simulation Laboratory": page_simulation_lab,
            "Breakthrough Analysis": page_breakthrough, "Concentration Profiles": page_profiles,
            "Sensitivity Analysis": page_sensitivity, "Experimental Data": page_experimental,
            "Model Comparison": page_model_comparison, "AI Research Assistant": page_ai,
            "Report Generator": page_report, "User Guide": page_guide}
def _to_expert():
    S["experience"] = EXPERT


if IS_GUIDED:
    guided.render(S, _to_expert)
else:
    DISPATCH[page]()
    st.markdown("<hr><small>ACAC-SIM · results depend on the stated assumptions and parameters; illustrative "
                "values are not measurements. Simulated removal of one contaminant does not establish "
                "drinking-water safety or regulatory compliance.</small>", unsafe_allow_html=True)
