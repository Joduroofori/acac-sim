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
