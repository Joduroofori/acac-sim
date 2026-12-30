"""Closed-form breakthrough models (Part VII).

Lab unit system used by all functions in this module
----------------------------------------------------
t      min          C0   mg/L        Q    L/min
m      g            q0   mg/g        Z    cm        u_s  cm/min
k_YN   1/min        tau  min
k_Th   L/(mg min)   (UI enters mL/(mg min); divide by 1000)
k_AB   L/(mg min)   N0   mg/L (mass adsorbed per unit bed volume)

Dimensional checks
------------------
Thomas:        k_Th [L mg^-1 min^-1] * (q0 m / Q [mg min L^-1] - C0 t [mg L^-1 min]) -> dimensionless
Yoon-Nelson:   k_YN [min^-1] * (tau - t) [min] -> dimensionless
Adams-Bohart:  k_AB C0 t  and  k_AB N0 Z / u_s  -> dimensionless

Mathematical relationships (Section 7.4)
----------------------------------------
Thomas and Yoon-Nelson are the same logistic function of time with
    k_YN = k_Th C0     and     tau = q0 m / (C0 Q).
A good fit of both therefore provides NO independent confirmation of any
mechanism. Adams-Bohart is the low-concentration (C << C0) limit of the
same logistic form (Bohart & Adams 1920) and must only be applied to the
initial part of the breakthrough curve.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit


def yoon_nelson(t, k_YN, tau):
    """C/C0 = 1 / (1 + exp[k_YN (tau - t)])"""
    return expit(k_YN * (np.asarray(t, float) - tau))


def thomas(t, k_Th, q0, m, Q, C0):
    """C/C0 = 1 / (1 + exp[k_Th (q0 m / Q - C0 t)])   (k_Th in L/(mg min))."""
    t = np.asarray(t, float)
    return expit(-k_Th * (q0 * m / Q - C0 * t))


def adams_bohart(t, k_AB, N0, Z, u_s, C0, limit=None):
    """C/C0 = exp(k_AB C0 t - k_AB N0 Z / u_s).

    If ``limit`` is given, values above the validity limit are returned as NaN so
    the approximation is never displayed outside its range.
    """
    t = np.asarray(t, float)
    y = np.exp(np.minimum(k_AB * C0 * t - k_AB * N0 * Z / u_s, 50.0))
    if limit is not None:
        y = np.where(y <= limit, y, np.nan)
    return y


def thomas_to_yoon_nelson(k_Th, q0, m, Q, C0):
    return {"k_YN": k_Th * C0, "tau": q0 * m / (C0 * Q)}


def yn_threshold_time(frac, k_YN, tau):
    """t at which C/C0 = frac; None if it would be negative (curve starts above frac)."""
    if not 0 < frac < 1:
        return None
    t = tau + np.log(frac / (1 - frac)) / k_YN
    return float(t) if t >= 0 else None


def thomas_threshold_time(frac, k_Th, q0, m, Q, C0):
    if not 0 < frac < 1:
        return None
    t = (q0 * m / Q - np.log(1 / frac - 1) / k_Th) / C0
    return float(t) if t >= 0 else None


def ab_threshold_time(frac, k_AB, N0, Z, u_s, C0, limit):
    """Only defined inside the validity range frac <= limit."""
    if not 0 < frac <= limit:
        return None
    t = (np.log(frac) + k_AB * N0 * Z / u_s) / (k_AB * C0)
    return float(t) if t >= 0 else None


def threshold_time_from_curve(t, y, frac):
    """First upward crossing of C/C0 = frac by linear interpolation of a sampled curve.

    Returns None when the curve never reaches the threshold within the simulated
    time, or when it already exceeds it at the first sample.
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    t, y = t[ok], y[ok]
    if len(y) < 2 or y[0] >= frac:
        return None
    idx = np.where((y[:-1] < frac) & (y[1:] >= frac))[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    return float(t[i] + (frac - y[i]) * (t[i + 1] - t[i]) / (y[i + 1] - y[i]))
