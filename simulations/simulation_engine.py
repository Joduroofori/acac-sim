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
from core.validation import (ValidationError, raise_on_errors, validate_column, validate_isotherm,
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


def _acceptable(res: TransportResult) -> bool:
    return (res.success and bool(np.all(np.isfinite(res.C))) and res.mass_balance_rel_error < 1e-3
            and res.min_C >= -1e-3 * res.C0)


def run_transport(col, iso, kin, s: TransportSettings, robust: bool = True) -> TransportResult:
    """Solve the column model. With ``robust=True`` (default) a failed or inaccurate solve is retried
    automatically with a ladder of alternative stiff solvers, tolerances and finer grids; the chosen
    attempt and every earlier one are recorded in ``res.info['attempts']``. A solve that is already
    acceptable on the first attempt is returned unchanged."""
    raise_on_errors(validate_column(col) + validate_isotherm(iso) + validate_kinetics(kin)
                    + validate_transport(s))
    if s.auto_horizon:
        t_end_h = units.s_to_h(s.horizon_factor * stoichiometric_time_s(col, iso))
        s = TransportSettings(**{**s.__dict__, "t_end_h": max(t_end_h, 0.05)})
    ladder = [(s.method, s.n_cells, s.rtol)]
    if robust:
        n2 = min(int(s.n_cells * 2), 300)
        ladder += [("Radau", s.n_cells, s.rtol), ("LSODA", s.n_cells, max(s.rtol, 1e-5)),
                   ("BDF", n2, s.rtol), ("Radau", n2, max(s.rtol, 1e-5))]
    attempts, best, last_err = [], None, None
    for method, n, rtol in ladder:
        s_try = TransportSettings(**{**s.__dict__, "method": method, "n_cells": n, "rtol": rtol})
        try:
            res = simulate(col, iso, kin, s_try)
        except ValidationError:
            raise
        except Exception as e:                      # solver crashed: record and try the next rung
            last_err = e
            attempts.append({"method": method, "cells": n, "rtol": rtol, "outcome": f"error: {e}"})
            continue
        ok = _acceptable(res)
        attempts.append({"method": method, "cells": n, "rtol": rtol,
                         "outcome": "accepted" if ok else "not accurate enough",
                         "mass_balance_error": res.mass_balance_rel_error})
        if best is None or (res.success and res.mass_balance_rel_error < best.mass_balance_rel_error):
            best = res
        if ok:
            best = res
            break
    if best is None:
        raise RuntimeError(f"The solver could not complete this case ({last_err}). "
                           "Try gentler inputs (longer bed, lower flow) or fewer cells.")
    best.info["t_end_h"] = s.t_end_h
    best.info["attempts"] = attempts
    best.info["recovered"] = len(attempts) > 1 and _acceptable(best)
    return best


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


def trust_assessment(res: TransportResult, iso: IsothermParams | None = None, sources: list[str] | None = None):
    """Plain-English reliability report. Returns dict(level, headline, items) where level is
    'good' | 'caution' | 'poor' for the NUMERICS and items is a list of (level, text) pairs.
    ``sources`` (optional) are the classifications of the inputs ('assumed', 'measured', ...)."""
    items = []
    level = "good"

    def lower(to):
        nonlocal level
        order = {"good": 0, "caution": 1, "poor": 2}
        if order[to] > order[level]:
            level = to

    if not res.success:
        items.append(("bad", "The numerical solver did not finish cleanly, so these results may be wrong."))
        lower("poor")
    else:
        items.append(("good", "The numerical solver finished without problems."))
    if res.info.get("recovered"):
        a = res.info["attempts"]
        items.append(("info", f"The first solver attempt was not accurate enough, so the app automatically "
                              f"switched strategy ({len(a)} attempts) and the final answer passed its checks."))
    mb = res.mass_balance_rel_error
    if mb < 1e-4:
        items.append(("good", f"No contaminant is lost or created by the maths (book-keeping error {mb:.1e})."))
    elif mb < 1e-2:
        items.append(("warn", f"Small book-keeping error in the contaminant balance ({mb:.1e}). "
                              "Results are usable but not perfect."))
        lower("caution")
    else:
        items.append(("bad", f"Large book-keeping error in the contaminant balance ({mb:.1e}). "
                             "Do not rely on these numbers."))
        lower("poor")
    if res.min_C < -1e-4 * res.C0:
        items.append(("warn", "The solver produced tiny negative concentrations (physically impossible). "
                              "Effects are small but a finer grid would be cleaner."))
        lower("caution")
    if res.info.get("cell_Peclet", 0) > 2:
        items.append(("warn", "The simulation grid is coarse relative to how sharp the front is. "
                              "Using more grid cells in Expert mode would sharpen the answer."))
        lower("caution")
    if res.C_out[-1] / res.C0 < 0.9:
        items.append(("info", "The simulated period ends before the filter is completely used up, which "
                              "does not affect the 'clean water' time."))
    if sources is not None:
        n_ass = sum(1 for x in sources if x in (None, "assumed"))
        if n_ass:
            items.append(("info", "Some inputs are illustrative assumptions rather than measurements. The "
                                  "behaviour is realistic, but exact times should not be used for real decisions "
                                  "until the key numbers (how strongly carbon holds the contaminant, and how "
                                  "fast) are measured."))
    headline = {"good": "High confidence in the calculation", "caution": "Use with some caution",
                "poor": "Low confidence: check inputs"}[level]
    return {"level": level, "headline": headline, "items": items}
