"""Parameter sweeps, grid-convergence and uncertainty propagation (Part X, XVI).

No trend is imposed: each case is a complete, independent model solution.
"""
from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pandas as pd

from core.parameters import ColumnParams, IsothermParams, KineticParams, TransportSettings
from models import adsorption_kinetics as kinmod
from models.column_geometry import compute_geometry
from models.fluid_dynamics import compute_hydraulics

from .simulation_engine import performance, run_transport, stoichiometric_time_s, time_series

SWEEP_PARAMETERS = {
    "Flow rate (mL/min)": "flow_mL_min",
    "Bed height (cm)": "bed_height_cm",
    "Inlet concentration (mg/L)": "C0_mg_L",
    "Particle diameter (mm)": "particle_diameter_mm",
}


def _kldf_for_particle(dp_mm, base_dp_mm, base_k, rule: str, De=None, exponent=2.0):
    if rule == "Constant k_LDF (no size dependence assumed)":
        return base_k
    if rule == "Glueckauf: k_LDF = 15 D_e / R_p² (user D_e)":
        return kinmod.glueckauf_kldf(De, dp_mm * 1e-3)
    if rule == "User power law: k_LDF ∝ d_p^(-n)":
        return base_k * (base_dp_mm / dp_mm) ** exponent
    raise ValueError(rule)


def run_sweep(col: ColumnParams, iso: IsothermParams, kin: KineticParams, s: TransportSettings,
              attr: str, values, threshold=0.10, exhaustion=0.90, particle_rule=None,
              De=None, exponent=2.0):
    """Run the transport model for each value of ``attr``.

    Returns (summary DataFrame, list of curve DataFrames). A common time horizon
    (the largest auto-horizon) is used so curves share an axis.
    """
    cases = []
    for v in values:
        c = replace(col, **{attr: float(v)})
        k = copy.copy(kin)
        if attr == "particle_diameter_mm" and particle_rule:
            k = KineticParams(k_LDF=_kldf_for_particle(v, col.particle_diameter_mm, kin.k_LDF,
                                                       particle_rule, De, exponent),
                              source="calculated")
        cases.append((v, c, k))
    if s.auto_horizon:
        t_end_h = max(s.horizon_factor * stoichiometric_time_s(c, iso) for _, c, _ in cases) / 3600
        s = replace(s, auto_horizon=False, t_end_h=t_end_h)
    rows, curves = [], []
    for v, c, k in cases:
        g = compute_geometry(c)
        h = compute_hydraulics(c)
        res = run_transport(c, iso, k, s)
        perf = performance(res, c, iso, threshold, exhaustion)
        ts = time_series(res, c)
        curves.append(pd.DataFrame({"value": v, "time_h": ts["time_h"], "C_over_C0": ts["C_over_C0"]}))
        rows.append({
            "value": v, "EBCT_min": g.EBCT_s / 60, "u_s_cm_min": g.u_s_m_s * 6000,
            "carbon_mass_g": g.m_c_g, "bed_volume_cm3": g.Vb_m3 * 1e6, "dP_kPa": h.dP_Pa / 1000,
            "k_LDF_1_s": k.k_LDF, "D_L_m2_s": res.info["D_L_m2_s"], "Pe_bed": res.info["Pe_bed"],
            f"t_b({threshold:.0%})_h": None if perf.t_b_s is None else perf.t_b_s / 3600,
            f"t_exh({exhaustion:.0%})_h": None if perf.t_exh_s is None else perf.t_exh_s / 3600,
            "t_st_h": perf.t_st_s / 3600,
            "V_treated_at_tb_L": perf.V_treated_tb_L, "q_dyn_at_tb_mg_g": perf.q_dyn_mg_g,
            "utilisation_at_tb_pct": perf.utilisation_pct, "LUB_cm": perf.LUB_cm,
            "q_star_C0_mg_g": perf.q_star_C0,
            "solid_uptake_end_mg": float(res.M_solid_mg[-1]),
            "mass_balance_error": res.mass_balance_rel_error, "solver_ok": res.success,
        })
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def grid_convergence(col, iso, kin, s: TransportSettings, cells=(20, 40, 80, 160), threshold=0.10):
    rows = []
    for n in cells:
        ss = replace(s, n_cells=int(n))
        res = run_transport(col, iso, kin, ss)
        p10 = performance(res, col, iso, threshold, 0.90)
        p50 = performance(res, col, iso, 0.50, 0.90)
        rows.append({"cells": n, "dz_mm": res.info["dz_m"] * 1000,
                     f"t_{threshold:.0%}_h": None if p10.t_b_s is None else p10.t_b_s / 3600,
                     "t_50%_h": None if p50.t_b_s is None else p50.t_b_s / 3600,
                     "t_90%_h": None if p10.t_exh_s is None else p10.t_exh_s / 3600,
                     "mass_balance_error": res.mass_balance_rel_error,
                     "runtime_s": res.runtime_s})
    df = pd.DataFrame(rows)
    key = f"t_{threshold:.0%}_h"
    if df[key].notna().all() and len(df) > 1:
        ref = df[key].iloc[-1]
        df["rel_change_vs_finest_pct"] = (df[key] - ref).abs() / ref * 100
    return df


def tolerance_study(col, iso, kin, s, rtols=(1e-4, 1e-5, 1e-6, 1e-7)):
    rows = []
    for r in rtols:
        res = run_transport(col, iso, kin, replace(s, rtol=r, atol=r * 1e-3))
        p = performance(res, col, iso, 0.10, 0.90)
        rows.append({"rtol": r, "t_10%_h": None if p.t_b_s is None else p.t_b_s / 3600,
                     "t_90%_h": None if p.t_exh_s is None else p.t_exh_s / 3600,
                     "mass_balance_error": res.mass_balance_rel_error, "nfev": res.nfev,
                     "runtime_s": res.runtime_s})
    return pd.DataFrame(rows)


def monte_carlo(col, iso, kin, s, rel_sd: dict, n=30, threshold=0.10, seed=0):
    """Propagate normally distributed relative uncertainty (truncated at > 0) in selected
    parameters to the breakthrough time. rel_sd maps 'k_LDF', 'q_max'/'K_F'/'K_d', 'K_L',
    'porosity', 'flow_mL_min' to relative standard deviations."""
    rng = np.random.default_rng(seed)
    out = []
    s = replace(s, n_cells=min(s.n_cells, 40))
    for _ in range(int(n)):
        c, i, k = copy.copy(col), copy.copy(iso), copy.copy(kin)
        for name, sd in rel_sd.items():
            if sd <= 0:
                continue
            f = max(rng.normal(1.0, sd), 0.05)
            if hasattr(c, name):
                setattr(c, name, getattr(c, name) * f)
            elif hasattr(i, name):
                setattr(i, name, getattr(i, name) * f)
            elif hasattr(k, name):
                setattr(k, name, getattr(k, name) * f)
        c.porosity = min(max(c.porosity, 0.2), 0.7)
        try:
            res = run_transport(c, i, k, s)
            p = performance(res, c, i, threshold, 0.9)
            out.append(None if p.t_b_s is None else p.t_b_s / 3600)
        except Exception:
            out.append(None)
    return np.array([x for x in out if x is not None], dtype=float)
