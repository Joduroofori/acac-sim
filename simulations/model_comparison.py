"""Side-by-side comparison of the PDE model and closed-form breakthrough models.

The comparison is descriptive: agreement between models that share a logistic
form (Thomas, Yoon-Nelson, and the Adams-Bohart initial limit) is expected by
construction and is not evidence for any mechanism.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models import breakthrough as bt

from .parameter_estimation import metrics
from .simulation_engine import closed_form_curves, closed_form_threshold_times


def compare(res, col, bparams, thresholds=(0.05, 0.10, 0.50, 0.90)):
    t_min = res.t_s / 60
    curves = {"1-D transport (PDE)": res.C_out / res.C0}
    curves.update(closed_form_curves(t_min, col, bparams))
    rows = []
    for name, y in curves.items():
        row = {"Model": name}
        for f in thresholds:
            if name.startswith("1-D"):
                tt = bt.threshold_time_from_curve(t_min, y, f)
            else:
                tt = closed_form_threshold_times(f, col, bparams)[name]
            row[f"t({f:.0%}) [h]"] = None if tt is None else tt / 60
        if not name.startswith("1-D"):
            ok = np.isfinite(y)
            row["RMSE vs PDE (overlap)"] = metrics(curves["1-D transport (PDE)"][ok], y[ok], 0)["RMSE"] \
                if ok.sum() > 2 else None
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame({"time_h": t_min / 60, **curves})


def compare_fits(t_min, y, fits: dict):
    rows = []
    for name, f in fits.items():
        if not f or not f.get("success"):
            rows.append({"Model": name, "Status": f.get("message", "not fitted") if f else "not fitted"})
            continue
        rows.append({"Model": name, "Status": "converged", **{k: v for k, v in f["metrics"].items()},
                     **{f"{k} ± SE": f"{v:.4g} ± {f['stderr'][k]:.2g}" for k, v in f["params"].items()}})
    return pd.DataFrame(rows)
