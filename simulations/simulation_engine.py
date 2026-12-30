"""Simulation engine: runs the selected model and computes performance indicators (Part XI).

Performance definitions
-----------------------
Instantaneous removal efficiency   eta(t) = (C0 - C_out(t)) / C0 * 100 %
Cumulative removal efficiency      eta_cum(t) = M_ads(t) / (Q C0 t) * 100 %
Net removal from the stream        M_ads(t) = Q * int_0^t (C0 - C_out) dtau      [mg]
    M_ads includes contaminant held in the liquid filling the voids. The solid
    inventory M_solid = sum(rho_b q dV) is reported separately; the difference is
    the liquid-phase hold-up eps*V_b*C_mean.
Dynamic capacity                   q_dyn = M_ads(t_b) / m_c                     [mg/g]
    evaluated at the selected breakthrough criterion t_b (working capacity).
Equilibrium capacity               q*(C0) from the isotherm (saturation capacity at feed).
Stoichiometric time                t_st = (eps V_b C0 + m_c q*(C0)) / (Q C0)
    time to deliver the mass needed to saturate the bed and its pore liquid; equal to
    the area above a complete breakthrough curve, int_0^inf (1 - C/C0) dt.
Bed utilisation (fraction of equilibrium capacity used at breakthrough)
    U_b = M_solid(t_b) / (m_c q*(C0)) * 100 %
Length of unused bed (LUB)         LUB = H (1 - t_b / t_st)
Treated volume at breakthrough     V_treated = Q t_b
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import cumulative_trapezoid

from core import units
from core.parameters import (BreakthroughModelParams, ColumnParams, IsothermParams,
                             KineticParams, TransportSettings)
from core.validation import (raise_on_errors, validate_column, validate_isotherm,
                             validate_kinetics, validate_transport)
from models import adsorption_equilibrium as eq
from models import breakthrough as bt
from models.column_geometry import compute_geometry
from models.transport_pde import TransportResult, simulate

DEFAULT_THRESHOLDS = (0.05, 0.10, 0.50, 0.90)


def stoichiometric_time_s(col: ColumnParams, iso: IsothermParams) -> float:
    g = compute_geometry(col)
    C0 = col.C0_mg_L
    q_star = float(eq.q_eq(C0, iso))
    m_liq = col.porosity * g.Vb_m3 * 1e3 * C0      # mg in voids
    m_sol = g.m_c_g * q_star                         # mg on carbon
    return (m_liq + m_sol) / (g.Q_m3_s * 1e3 * C0)


@dataclass
class Performance:
    threshold: float
    t_b_s: float | None
    t_exh_s: float | None
    exhaustion_threshold: float
    t_st_s: float
    q_star_C0: float
    M_ads_tb_mg: float | None
    q_dyn_mg_g: float | None
    utilisation_pct: float | None
    LUB_cm: float | None
    V_treated_tb_L: float | None
    final: dict = field(default_factory=dict)


def run_transport(col, iso, kin, s: TransportSettings) -> TransportResult:
    raise_on_errors(validate_column(col) + validate_isotherm(iso) + validate_kinetics(kin)
                    + validate_transport(s))
    if s.auto_horizon:
        t_end_h = units.s_to_h(s.horizon_factor * stoichiometric_time_s(col, iso))
        s = TransportSettings(**{**s.__dict__, "t_end_h": max(t_end_h, 0.05)})
    res = simulate(col, iso, kin, s)
    res.info["t_end_h"] = s.t_end_h
    return res


def time_series(res: TransportResult, col: ColumnParams):
    """DataFrame-ready dict of outlet-based performance time series."""
    g = compute_geometry(col)
    t = res.t_s
    C0 = res.C0
    Cout = res.C_out
    M_ads = g.Q_m3_s * 1e3 * cumulative_trapezoid(C0 - Cout, t, initial=0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        eta_cum = np.where(t > 0, M_ads / (g.Q_m3_s * 1e3 * C0 * t) * 100, 100.0)
    return {
        "time_min": t / 60, "time_h": t / 3600, "C_out_mg_L": Cout, "C_over_C0": Cout / C0,
        "removal_eff_pct": (C0 - Cout) / C0 * 100, "cumulative_removal_pct": eta_cum,
        "M_ads_mg": M_ads, "M_solid_mg": res.M_solid_mg, "M_liquid_mg": res.M_liquid_mg,
        "V_treated_L": g.Q_m3_s * 1e3 * t,
        "q_mean_mg_g": res.M_solid_mg / g.m_c_g,
    }


def performance(res: TransportResult, col: ColumnParams, iso: IsothermParams,
                threshold=0.10, exhaustion=0.90) -> Performance:
    g = compute_geometry(col)
    ts = time_series(res, col)
    y = ts["C_over_C0"]
    tb = bt.threshold_time_from_curve(res.t_s, y, threshold)
    te = bt.threshold_time_from_curve(res.t_s, y, exhaustion)
    tst = stoichiometric_time_s(col, iso)
    q_star = float(eq.q_eq(col.C0_mg_L, iso))
    perf = Performance(threshold=threshold, t_b_s=tb, t_exh_s=te, exhaustion_threshold=exhaustion,
                       t_st_s=tst, q_star_C0=q_star, M_ads_tb_mg=None, q_dyn_mg_g=None,
                       utilisation_pct=None, LUB_cm=None, V_treated_tb_L=None)
    if tb is not None:
        M_tb = float(np.interp(tb, res.t_s, ts["M_ads_mg"]))
        Msol_tb = float(np.interp(tb, res.t_s, res.M_solid_mg))
        perf.M_ads_tb_mg = M_tb
        perf.q_dyn_mg_g = M_tb / g.m_c_g
        perf.utilisation_pct = Msol_tb / (g.m_c_g * q_star) * 100 if q_star > 0 else None
        perf.LUB_cm = col.bed_height_cm * (1 - tb / tst)
        perf.V_treated_tb_L = g.Q_m3_s * 1e3 * tb
    perf.final = {k: float(v[-1]) for k, v in ts.items()}
    return perf


def closed_form_curves(t_min, col: ColumnParams, b: BreakthroughModelParams):
    """Evaluate the three closed-form breakthrough models at times t_min [min]."""
    g = compute_geometry(col)
    Q_L_min = col.flow_mL_min / 1000
    u_s_cm_min = g.u_s_m_s * 100 * 60
    return {
        "Yoon–Nelson": bt.yoon_nelson(t_min, b.k_YN_per_min, b.tau_YN_min),
        "Thomas": bt.thomas(t_min, b.k_Th_mL_mg_min / 1000, b.q0_Th_mg_g, g.m_c_g, Q_L_min, col.C0_mg_L),
        "Adams–Bohart": bt.adams_bohart(t_min, b.k_AB_L_mg_min, b.N0_AB_mg_L, col.bed_height_cm,
                                        u_s_cm_min, col.C0_mg_L, limit=b.AB_validity_limit),
    }


def closed_form_threshold_times(frac, col: ColumnParams, b: BreakthroughModelParams):
    g = compute_geometry(col)
    Q = col.flow_mL_min / 1000
    return {
        "Yoon–Nelson": bt.yn_threshold_time(frac, b.k_YN_per_min, b.tau_YN_min),
        "Thomas": bt.thomas_threshold_time(frac, b.k_Th_mL_mg_min / 1000, b.q0_Th_mg_g, g.m_c_g, Q,
                                           col.C0_mg_L),
        "Adams–Bohart": bt.ab_threshold_time(frac, b.k_AB_L_mg_min, b.N0_AB_mg_L, col.bed_height_cm,
                                             g.u_s_m_s * 6000, col.C0_mg_L, b.AB_validity_limit),
    }


def consistent_breakthrough_params(col, iso, k_Th_mL_mg_min=0.20) -> BreakthroughModelParams:
    """Illustrative closed-form parameters made consistent with the isotherm:
    q0 = q*(C0), tau = q0 m/(C0 Q), k_YN = k_Th C0, N0 = rho_b q0."""
    g = compute_geometry(col)
    q0 = float(eq.q_eq(col.C0_mg_L, iso))
    Q = col.flow_mL_min / 1000
    k_Th = k_Th_mL_mg_min / 1000
    return BreakthroughModelParams(
        k_YN_per_min=k_Th * col.C0_mg_L, tau_YN_min=q0 * g.m_c_g / (col.C0_mg_L * Q),
        k_Th_mL_mg_min=k_Th_mL_mg_min, q0_Th_mg_g=q0,
        k_AB_L_mg_min=k_Th, N0_AB_mg_L=col.bulk_density_g_cm3 * 1000 * q0, source="assumed")


def numerical_diagnostics(res: TransportResult) -> list[tuple[str, str, str]]:
    """List of (check, status, detail)."""
    out = []
    out.append(("Solver convergence", "PASS" if res.success else "FAIL", res.message))
    mb = res.mass_balance_rel_error
    out.append(("Global mass balance", "PASS" if mb < 1e-4 else ("WARN" if mb < 1e-2 else "FAIL"),
                f"max relative error {mb:.2e} (|M_in - M_out - ΔM_liquid - ΔM_solid| / M_in)"))
    neg_tol = -1e-6 * res.C0
    out.append(("Nonnegative concentrations", "PASS" if res.min_C >= neg_tol else "WARN",
                f"min C = {res.min_C:.3e} mg/L (values are not clipped)"))
    qmin = float(res.q.min())
    out.append(("Nonnegative loading", "PASS" if qmin >= -1e-6 else "WARN", f"min q = {qmin:.3e} mg/g"))
    Pec = res.info.get("cell_Peclet", 0)
    out.append(("Cell Peclet number", "INFO", f"u_s Δz / D_ax = {Pec:.2f}" +
                (" (> 2: grid-limited front resolution; refine grid)" if Pec > 2 else "")))
    if not res.success:
        out.append(("Advice", "INFO", "Try BDF/Radau, loosen rtol, or reduce the number of cells."))
    return out
