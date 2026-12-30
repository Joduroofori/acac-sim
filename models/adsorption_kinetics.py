"""Adsorption kinetics (Part VI).

Linear driving force (LDF) model
--------------------------------
    dq/dt = k_LDF (q* - q)

q is the particle-averaged loading, q* the loading in equilibrium with the local
liquid concentration. The LDF model lumps external film transfer, intraparticle
(pore/surface) diffusion and the surface adsorption step into a single first-order
rate constant k_LDF [1/s]. For spherical particles with intraparticle diffusion
control, Glueckauf's approximation gives k_LDF ~ 15 D_e / R_p^2 (Glueckauf 1955,
Trans. Faraday Soc. 51:1540); ACAC-SIM does NOT apply this automatically because
D_e is not known for an unspecified contaminant. The user must supply k_LDF or an
explicit relationship (see sensitivity analysis, particle size section).

Batch (closed-vessel) uptake models
-----------------------------------
Pseudo-first-order (Lagergren) and pseudo-second-order (Ho-McKay) models are
empirical rate laws fitted to batch uptake data q_t(t). Their rate constants
depend on the batch conditions (dose, C0, agitation) and are NOT fundamental
column transport coefficients; they are provided for batch-data analysis only.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit


def ldf_rate(q, q_star, k_ldf):
    return k_ldf * (q_star - q)


def ldf_uptake_constant_qstar(t, q_star, k_ldf, q0=0.0):
    """Analytical LDF solution for constant q*: q(t) = q* - (q* - q0) exp(-k t)."""
    t = np.asarray(t, float)
    return q_star - (q_star - q0) * np.exp(-k_ldf * t)


def glueckauf_kldf(De_m2_s: float, particle_diameter_m: float) -> float:
    """k_LDF = 15 D_e / R_p^2 (only if the user supplies an effective diffusivity)."""
    Rp = particle_diameter_m / 2
    return 15.0 * De_m2_s / Rp**2


def film_coefficient_wakao(u_s, d_p, mu, rho, D_m):
    """External (film) mass-transfer coefficient k_f [m/s], Wakao & Funazkri (1978):
    Sh = 2 + 1.1 Sc^(1/3) Re_p^0.6, valid roughly 3 < Re_p < 10^4 and a usable estimate below that.
    D_m is the molecular diffusivity of the solute in water [m^2/s] (typically 4e-10 to 1e-9)."""
    Re = rho * u_s * d_p / mu
    Sc = mu / (rho * D_m)
    Sh = 2.0 + 1.1 * Sc ** (1.0 / 3.0) * max(Re, 0.0) ** 0.6
    return Sh * D_m / d_p


def estimate_kldf(col, iso, D_s_m2_s=1e-11, D_m_m2_s=8e-10):
    """Two-resistance estimate of the LDF coefficient [1/s]:

        1 / k_LDF = 1 / k_film + 1 / k_int
        k_film = 3 k_f C0 / (R_p rho_p q*(C0))        (liquid-film resistance, linearised)
        k_int  = 15 D_s / R_p^2                       (Glueckauf, intraparticle diffusion)

    Returns a dict with k_LDF, the two contributions and which resistance controls. This is an
    ESTIMATE from correlations and an assumed intraparticle diffusivity D_s; measured data should
    replace it when available."""
    from core import constants, units
    from . import adsorption_equilibrium as eq
    from .column_geometry import compute_geometry
    g = compute_geometry(col)
    rho = constants.water_density(col.temperature_C)
    mu = constants.water_viscosity(col.temperature_C)
    d_p = units.mm_to_m(col.particle_diameter_mm)
    Rp = d_p / 2.0
    kf = film_coefficient_wakao(g.u_s_m_s, d_p, mu, rho, D_m_m2_s)
    qstar = float(eq.q_eq(col.C0_mg_L, iso))                 # mg/g
    rho_p_g_m3 = col.particle_density_g_cm3 * 1e6            # g/m3
    C0_mg_m3 = col.C0_mg_L * 1e3
    k_film = 3.0 * kf * C0_mg_m3 / (Rp * rho_p_g_m3 * max(qstar, 1e-12))
    k_int = 15.0 * D_s_m2_s / Rp**2
    k = 1.0 / (1.0 / k_film + 1.0 / k_int)
    return {"k_LDF": k, "k_film": k_film, "k_intra": k_int, "k_f_m_s": kf,
            "controlling": "liquid film" if k_film < k_int else "diffusion inside the grain"}


def pfo(t, qe, k1):
    """Pseudo-first-order: q_t = q_e (1 - exp(-k1 t)) [empirical]."""
    return qe * (1 - np.exp(-k1 * np.asarray(t, float)))


def pso(t, qe, k2):
    """Pseudo-second-order: q_t = k2 q_e^2 t / (1 + k2 q_e t) [empirical]."""
    t = np.asarray(t, float)
    return k2 * qe**2 * t / (1 + k2 * qe * t)


def fit_batch_kinetics(t, q, model: str):
    t = np.asarray(t, float)
    q = np.asarray(q, float)
    f = pfo if model == "PFO" else pso
    p0 = [q.max() * 1.05, 1.0 / max(np.median(t), 1e-9)]
    if model == "PSO":
        p0[1] = p0[1] / max(q.max(), 1e-9)
    popt, pcov = curve_fit(f, t, q, p0=p0, bounds=([1e-12, 1e-12], [1e6, 1e6]), maxfev=20000)
    pred = f(t, *popt)
    resid = q - pred
    return {"model": model, "qe": popt[0], "k": popt[1],
            "stderr": np.sqrt(np.diag(pcov)), "rmse": float(np.sqrt(np.mean(resid**2))),
            "note": "Empirical batch rate constant; not a column mass-transfer coefficient."}
