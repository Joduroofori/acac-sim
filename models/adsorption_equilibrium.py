"""Adsorption equilibrium isotherms (Part V).

Units: C in mg/L, q in mg/g.

Langmuir   q* = q_max K_L C / (1 + K_L C)
    Assumes monolayer coverage of energetically equivalent, independent sites with no
    lateral interactions; predicts a finite saturation capacity q_max.
Freundlich q* = K_F C^(1/n)
    Empirical; consistent with heterogeneous surfaces. Has no finite saturation
    capacity and an infinite slope at C -> 0 when n > 1, so it should not be
    extrapolated beyond the concentration range of the data it was fitted to.
    K_F units are (mg/g)(L/mg)^(1/n) - they change with n, which is why K_F values
    obtained with different units of C are not comparable.
Linear     q* = K_d C
    Henry's-law region (low concentration); K_d in L/g.

No parameter set here represents a real contaminant/carbon pair. Real values
must come from measured isotherms or a traceable literature source.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from core.parameters import IsothermParams

MODEL_INFO = {
    "Langmuir": {
        "equation": r"q^* = \dfrac{q_{\max} K_L C}{1 + K_L C}",
        "physical": "Monolayer adsorption on a finite number of identical sites. q_max is the "
                    "monolayer capacity and K_L the affinity (binding) constant.",
        "assumptions": "Homogeneous surface; one adsorbate per site; no interaction between "
                       "adsorbed molecules; reversible equilibrium.",
        "parameters": "q_max [mg/g], K_L [L/mg]",
        "applicability": "Single solutes on carbons where uptake levels off at high concentration.",
        "limitations": "Real activated carbon is heterogeneous; fitted q_max is a model parameter, "
                       "not necessarily a physical monolayer capacity.",
    },
    "Freundlich": {
        "equation": r"q^* = K_F C^{1/n}",
        "physical": "Empirical power law describing heterogeneous surfaces with a distribution of "
                    "site energies. n > 1 indicates favourable adsorption.",
        "assumptions": "None mechanistic; purely empirical.",
        "parameters": "K_F [(mg/g)(L/mg)^(1/n)], n [-]",
        "applicability": "Intermediate concentration ranges; widely used for organics on carbon.",
        "limitations": "No saturation limit; unrealistic at very low or very high C; parameters "
                       "depend on the concentration units used.",
    },
    "Linear": {
        "equation": r"q^* = K_d C",
        "physical": "Henry's-law region where uptake is proportional to concentration.",
        "assumptions": "Dilute solution far below saturation.",
        "parameters": "K_d [L/g]",
        "applicability": "Trace contaminants; analytical benchmark solutions exist.",
        "limitations": "Overpredicts uptake at higher concentration; gives no self-sharpening front.",
    },
}


def langmuir(C, q_max, K_L):
    C = np.asarray(C, dtype=float)
    return q_max * K_L * C / (1.0 + K_L * C)


def freundlich(C, K_F, n):
    C = np.asarray(C, dtype=float)
    return K_F * np.power(np.maximum(C, 0.0), 1.0 / n)


def linear(C, K_d):
    return K_d * np.asarray(C, dtype=float)


def q_eq(C, p: IsothermParams):
    """Equilibrium loading for the selected model [mg/g]."""
    if p.model == "Langmuir":
        return langmuir(C, p.q_max, p.K_L)
    if p.model == "Freundlich":
        return freundlich(C, p.K_F, p.n_F)
    if p.model == "Linear":
        return linear(C, p.K_d)
    raise ValueError(f"Unknown isotherm {p.model}")


def dq_dC(C, p: IsothermParams):
    """Derivative dq*/dC [L/g] (used for Jacobians and favourability checks)."""
    C = np.asarray(C, dtype=float)
    if p.model == "Langmuir":
        return p.q_max * p.K_L / (1.0 + p.K_L * C) ** 2
    if p.model == "Freundlich":
        Cs = np.maximum(C, 1e-12)
        return p.K_F / p.n_F * Cs ** (1.0 / p.n_F - 1.0)
    return np.full_like(C, p.K_d)


def separation_factor(p: IsothermParams, C0: float):
    """Langmuir separation factor R_L = 1/(1 + K_L C0); 0<R_L<1 favourable."""
    if p.model != "Langmuir":
        return None
    return 1.0 / (1.0 + p.K_L * C0)


def fit_isotherm(C, q, model: str):
    """Nonlinear least-squares isotherm fit. Returns dict with params, std errors, metrics."""
    C = np.asarray(C, float)
    q = np.asarray(q, float)
    if model == "Langmuir":
        f, p0, bounds, names = langmuir, [q.max() * 1.2, 1.0 / max(np.median(C), 1e-6)], \
            ([1e-9, 1e-9], [1e5, 1e4]), ["q_max", "K_L"]
    elif model == "Freundlich":
        f, p0, bounds, names = freundlich, [max(q.min(), 1e-3), 2.0], ([1e-9, 0.1], [1e5, 20]), ["K_F", "n_F"]
    elif model == "Linear":
        f, p0, bounds, names = linear, [np.sum(q * C) / np.sum(C * C)], ([0], [1e5]), ["K_d"]
    else:
        raise ValueError(model)
    popt, pcov = curve_fit(f, C, q, p0=p0, bounds=bounds, maxfev=20000)
    pred = f(C, *popt)
    resid = q - pred
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((q - q.mean()) ** 2))
    perr = np.sqrt(np.diag(pcov)) if np.all(np.isfinite(pcov)) else np.full(len(popt), np.nan)
    return {"model": model, "params": dict(zip(names, popt)), "stderr": dict(zip(names, perr)),
            "rmse": float(np.sqrt(np.mean(resid**2))), "r2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
            "pred": pred}
