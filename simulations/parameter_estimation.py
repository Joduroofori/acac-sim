"""Experimental data handling and parameter estimation (Part XII).

Validation never deletes observations silently: it returns a report of every
issue with row indices, and the user decides what to exclude.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, least_squares

from core.parameters import ColumnParams, IsothermParams, KineticParams, TransportSettings
from models import adsorption_equilibrium as eq_models
from models import breakthrough as bt
from models.column_geometry import compute_geometry
from models.transport_pde import simulate

TIME_FACTORS_TO_MIN = {"s": 1 / 60, "min": 1.0, "h": 60.0}


def load_table(file, name: str) -> pd.DataFrame:
    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    return pd.read_csv(file, comment="#")


@dataclass
class DataIssue:
    kind: str
    rows: list
    message: str


def validate_dataset(df: pd.DataFrame, time_col, cin_col, cout_col) -> list[DataIssue]:
    issues = []
    for c in (time_col, cin_col, cout_col):
        if c not in df.columns:
            issues.append(DataIssue("missing column", [], f"Column '{c}' not found."))
    if issues:
        return issues
    for c in (time_col, cin_col, cout_col):
        num = pd.to_numeric(df[c], errors="coerce")
        bad = df.index[num.isna() & df[c].notna()].tolist()
        if bad:
            issues.append(DataIssue("non-numeric", bad, f"'{c}' has non-numeric entries (invalid units/text?)."))
        miss = df.index[df[c].isna()].tolist()
        if miss:
            issues.append(DataIssue("missing values", miss, f"'{c}' has missing values."))
        neg = df.index[num < 0].tolist()
        if neg:
            issues.append(DataIssue("negative values", neg, f"'{c}' has negative values."))
    t = pd.to_numeric(df[time_col], errors="coerce")
    if not t.dropna().is_monotonic_increasing:
        issues.append(DataIssue("unsorted time", [], "Time values are not in increasing order."))
    dup = df.index[df.duplicated(keep="first")].tolist()
    if dup:
        issues.append(DataIssue("duplicate rows", dup, "Exact duplicate observations found."))
    duptime = df.index[t.duplicated(keep=False) & t.notna()].tolist()
    if "replicate" not in " ".join(map(str.lower, df.columns)) and duptime:
        issues.append(DataIssue("repeated times", duptime,
                                "Several rows share a time value and no replicate column is present."))
    cin = pd.to_numeric(df[cin_col], errors="coerce")
    cout = pd.to_numeric(df[cout_col], errors="coerce")
    over = df.index[cout > 1.2 * cin].tolist()
    if over:
        issues.append(DataIssue("inconsistent columns", over,
                                "Outlet exceeds 120 % of inlet (possible column mix-up, desorption or "
                                "analytical error)."))
    if cin.notna().any() and cin.std() > 0.1 * cin.mean():
        issues.append(DataIssue("variable inlet", [], f"Inlet concentration varies (CV = "
                                f"{cin.std() / cin.mean():.0%}); models assume constant C0."))
    return issues


def prepare(df, time_col, cin_col, cout_col, time_unit, exclude_rows=(), sort=True):
    d = df.drop(index=list(exclude_rows), errors="ignore").copy()
    d["t_min"] = pd.to_numeric(d[time_col], errors="coerce") * TIME_FACTORS_TO_MIN[time_unit]
    d["C_in"] = pd.to_numeric(d[cin_col], errors="coerce")
    d["C_out"] = pd.to_numeric(d[cout_col], errors="coerce")
    d = d.dropna(subset=["t_min", "C_in", "C_out"])
    if sort:
        d = d.sort_values("t_min")
    C0 = float(d["C_in"].mean())
    d["y"] = d["C_out"] / C0
    return d, C0


def metrics(y, yhat, n_params):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    r = y - yhat
    n = len(y)
    ss_res = float(np.sum(r**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    out = {"N": n, "RMSE": float(np.sqrt(ss_res / n)), "MAE": float(np.mean(np.abs(r))),
           "R2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan}
    if n > n_params + 1 and ss_res > 0:
        out["AIC"] = n * np.log(ss_res / n) + 2 * n_params
    return out


def _wrap(names, popt, pcov, y, yhat, success, message, units_):
    perr = np.sqrt(np.diag(pcov)) if pcov is not None and np.all(np.isfinite(pcov)) else \
        np.full(len(popt), np.nan)
    return {"params": dict(zip(names, map(float, popt))), "stderr": dict(zip(names, map(float, perr))),
            "units": units_, "metrics": metrics(y, yhat, len(popt)), "success": success,
            "message": message, "residuals": np.asarray(y) - np.asarray(yhat)}


def fit_yoon_nelson(t_min, y):
    t, y = np.asarray(t_min, float), np.asarray(y, float)
    tau0 = float(np.interp(0.5, np.maximum.accumulate(y), t)) if y.max() > 0.5 else t.max()
    try:
        popt, pcov, info, msg, ier = curve_fit(bt.yoon_nelson, t, y, p0=[4 / max(t.max(), 1e-9) * 2, tau0],
                                               bounds=([1e-8, 0], [1e3, 1e3 * t.max() + 1]),
                                               full_output=True, maxfev=20000)
        ok = ier in (1, 2, 3, 4)
    except RuntimeError as e:
        return {"success": False, "message": str(e)}
    return _wrap(["k_YN", "tau"], popt, pcov, y, bt.yoon_nelson(t, *popt), ok, msg,
                 {"k_YN": "1/min", "tau": "min"})


def fit_thomas(t_min, y, m_g, Q_L_min, C0):
    t, y = np.asarray(t_min, float), np.asarray(y, float)
    yn = fit_yoon_nelson(t, y)
    if not yn.get("success", False):
        return yn
    k0 = yn["params"]["k_YN"] / C0
    q00 = yn["params"]["tau"] * C0 * Q_L_min / m_g
    f = lambda tt, k, q0: bt.thomas(tt, k, q0, m_g, Q_L_min, C0)
    try:
        popt, pcov, info, msg, ier = curve_fit(f, t, y, p0=[k0, q00], bounds=([1e-10, 1e-6], [10, 1e5]),
                                               full_output=True, maxfev=20000)
    except RuntimeError as e:
        return {"success": False, "message": str(e)}
    res = _wrap(["k_Th", "q0"], popt, pcov, y, f(t, *popt), ier in (1, 2, 3, 4), msg,
                {"k_Th": "L/(mg·min)", "q0": "mg/g"})
    res["note"] = ("Thomas and Yoon–Nelson are algebraically equivalent (k_YN = k_Th·C0, "
                   "τ = q0·m/(C0·Q)); identical fits do not independently validate a mechanism.")
    return res


def fit_adams_bohart(t_min, y, Z_cm, u_s_cm_min, C0, limit=0.15):
    t, y = np.asarray(t_min, float), np.asarray(y, float)
    m = (y > 0) & (y <= limit)
    if m.sum() < 3:
        return {"success": False, "message": f"Fewer than 3 points with 0 < C/C0 ≤ {limit}; "
                                             "Adams–Bohart (initial-region model) cannot be fitted."}
    tt, yy = t[m], y[m]
    # linearised initial guess: ln y = k C0 t - k N0 Z/u
    slope, icpt = np.polyfit(tt, np.log(yy), 1)
    k0 = max(slope / C0, 1e-9)
    N00 = max(-icpt * u_s_cm_min / (k0 * Z_cm), 1.0)
    f = lambda x, k, N0: bt.adams_bohart(x, k, N0, Z_cm, u_s_cm_min, C0)
    try:
        popt, pcov, info, msg, ier = curve_fit(f, tt, yy, p0=[k0, N00], bounds=([1e-12, 1e-6], [10, 1e8]),
                                               full_output=True, maxfev=20000)
    except RuntimeError as e:
        return {"success": False, "message": str(e)}
    res = _wrap(["k_AB", "N0"], popt, pcov, yy, f(tt, *popt), ier in (1, 2, 3, 4), msg,
                {"k_AB": "L/(mg·min)", "N0": "mg/L"})
    res["n_points_used"] = int(m.sum())
    res["note"] = f"Fitted only to points with C/C0 ≤ {limit} (initial breakthrough region)."
    return res


def fit_transport_model(t_min, y, col: ColumnParams, iso: IsothermParams, kin: KineticParams,
                        s: TransportSettings, fit_qmax=False, n_cells=40):
    """Estimate k_LDF (and optionally the capacity parameter) of the 1-D PDE model by
    nonlinear least squares on log-parameters. Each residual evaluation solves the PDE."""
    t_s = np.asarray(t_min, float) * 60
    y = np.asarray(y, float)
    cap_name = eq_models.CAPACITY_PARAM[iso.model]
    s2 = replace(s, n_cells=n_cells, auto_horizon=False, t_end_h=float(t_s.max() / 3600) * 1.0001,
                 rtol=1e-5, atol=1e-8)
    t_eval = np.unique(np.concatenate([[0.0], t_s]))

    def model(theta):
        k = KineticParams(k_LDF=float(np.exp(theta[0])))
        i = replace(iso, **{cap_name: float(np.exp(theta[1]))}) if fit_qmax else iso
        r = simulate(col, i, k, s2, t_eval_s=t_eval)
        if not r.success or len(r.t_s) != len(t_eval):
            return np.full_like(t_s, 1e3)
        return np.interp(t_s, r.t_s, r.C_out / r.C0)

    x0 = [np.log(kin.k_LDF)] + ([np.log(getattr(iso, cap_name))] if fit_qmax else [])
    lb = [np.log(1e-7)] + ([np.log(getattr(iso, cap_name) * 1e-2)] if fit_qmax else [])
    ub = [np.log(10.0)] + ([np.log(getattr(iso, cap_name) * 1e2)] if fit_qmax else [])
    sol = least_squares(lambda th: model(th) - y, x0, bounds=(lb, ub), x_scale=1.0,
                        diff_step=1e-3, max_nfev=60)
    names = ["k_LDF"] + ([cap_name] if fit_qmax else [])
    popt = np.exp(sol.x)
    # covariance of log-params -> delta method for params
    try:
        J = sol.jac
        dof = max(len(y) - len(popt), 1)
        s2r = 2 * sol.cost / dof
        cov_log = np.linalg.inv(J.T @ J) * s2r
        pcov = np.diag(popt) @ cov_log @ np.diag(popt)
    except np.linalg.LinAlgError:
        pcov = None
    yhat = model(sol.x)
    return _wrap(names, popt, pcov, y, yhat, bool(sol.success), sol.message,
                 {"k_LDF": "1/s", cap_name: {"q_max": "mg/g", "K_F": "(mg/g)(L/mg)^(1/n)",
                                             "K_d": "L/g"}[cap_name]})
