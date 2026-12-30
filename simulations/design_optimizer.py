"""Design assistant: size the carbon bed for a service target and compare costs.

All searches use the full 1-D column model (coarser grid for speed). Costs are ILLUSTRATIVE
user-supplied prices, not market data; the point is to compare designs, not to quote a price.

* ``min_height_for_target``  smallest bed height whose breakthrough time reaches a target run time
* ``max_flow_for_target``    largest flow a given bed can treat for a target run time
* ``cost_curve``             run time, treated volume, carbon use and cost per m³ versus bed height
* ``sweet_spot``             shortest bed whose cost is within a tolerance of the cheapest tested bed
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from core import units
from core.parameters import ColumnParams, IsothermParams, KineticParams, TransportSettings
from models.column_geometry import compute_geometry
from models.fluid_dynamics import compute_hydraulics
from . import simulation_engine as se


@dataclass
class CostParams:
    carbon_price_per_kg: float = 3.0          # currency units per kg of carbon
    changeout_fixed: float = 40.0             # labour, disposal, downtime per change-out
    vessel_cost_per_L_bed: float = 1.5        # vessel & handling cost per litre of bed per change-out
    electricity_per_kWh: float = 0.15
    pump_efficiency: float = 0.55


def _fast(s: TransportSettings, cells: int) -> TransportSettings:
    return replace(s, n_cells=cells, auto_horizon=True)


def breakthrough_time_h(col, iso, kin, s, threshold, cells=40):
    """Breakthrough time [h] at C/C0 = threshold, or None if never reached in the horizon."""
    res = se.run_transport(col, iso, kin, _fast(s, cells))
    perf = se.performance(res, col, iso, threshold)
    return (perf.t_b_s / 3600.0) if perf.t_b_s is not None else None


def min_height_for_target(col: ColumnParams, iso, kin, s, target_h, threshold,
                          H_min_cm=5.0, H_max_cm=300.0, tol_cm=0.5, cells=40):
    """Smallest bed height [cm] giving breakthrough time >= target_h. Returns (height_cm|None, message)."""
    f = lambda H: breakthrough_time_h(replace(col, bed_height_cm=H), iso, kin, s, threshold, cells) or 0.0
    if f(H_max_cm) < target_h:
        return None, (f"Even a {H_max_cm:.0f} cm bed cannot keep the water clean for the target time at this "
                      "flow. Reduce the flow, use a wider column with the same height, or accept a shorter run.")
    if f(H_min_cm) >= target_h:
        return H_min_cm, "Even the shortest bed tested meets the target."
    lo, hi = H_min_cm, H_max_cm
    for _ in range(40):
        if hi - lo <= tol_cm:
            break
        mid = 0.5 * (lo + hi)
        (hi, lo) = (mid, lo) if f(mid) >= target_h else (hi, mid)
    return hi, "ok"


def max_flow_for_target(col: ColumnParams, iso, kin, s, target_h, threshold,
                        Q_min=0.5, Q_max=2000.0, tol_rel=0.02, cells=40):
    """Largest flow [mL/min] that still gives breakthrough time >= target_h for the given bed."""
    f = lambda Q: breakthrough_time_h(replace(col, flow_mL_min=Q), iso, kin, s, threshold, cells) or 0.0
    if f(Q_min) < target_h:
        return None, "Even a very low flow cannot meet the target with this bed. Use a taller or wider bed."
    if f(Q_max) >= target_h:
        return Q_max, "The bed meets the target even at the maximum flow tested."
    lo, hi = Q_min, Q_max
    for _ in range(40):
        if (hi - lo) / hi <= tol_rel:
            break
        mid = 0.5 * (lo + hi)
        (lo, hi) = (mid, hi) if f(mid) >= target_h else (lo, mid)
    return lo, "ok"


def cost_curve(col: ColumnParams, iso, kin, s, threshold, heights_cm, cost: CostParams, cells=40) -> pd.DataFrame:
    rows = []
    for H in heights_cm:
        c = replace(col, bed_height_cm=float(H))
        res = se.run_transport(c, iso, kin, _fast(s, cells))
        perf = se.performance(res, c, iso, threshold)
        g = compute_geometry(c)
        if perf.t_b_s is None or perf.t_b_s <= 0:
            continue
        hyd = compute_hydraulics(c)
        V_L = perf.V_treated_tb_L
        carbon_kg = g.m_c_g / 1000.0
        bed_L = g.Vb_m3 * 1e3
        energy_kWh = hyd.dP_Pa * g.Q_m3_s * perf.t_b_s / cost.pump_efficiency / 3.6e6
        total = (carbon_kg * cost.carbon_price_per_kg + cost.changeout_fixed
                 + bed_L * cost.vessel_cost_per_L_bed + energy_kWh * cost.electricity_per_kWh)
        rows.append({"bed_height_cm": float(H), "clean_time_h": perf.t_b_s / 3600.0, "water_treated_L": V_L,
                     "carbon_kg": carbon_kg, "bed_litres": bed_L, "utilisation_pct": perf.utilisation_pct,
                     "pressure_drop_kPa": hyd.dP_Pa / 1000.0, "cost_per_cycle": total,
                     "cost_per_m3": total / (V_L / 1000.0), "carbon_per_m3_g": g.m_c_g / (V_L / 1000.0)})
    return pd.DataFrame(rows)


def sweet_spot(df: pd.DataFrame, tolerance=0.05):
    """Index of the shortest bed whose cost per m³ is within ``tolerance`` of the cheapest bed tested."""
    if df.empty:
        return None
    best = df["cost_per_m3"].min()
    ok = df[df["cost_per_m3"] <= best * (1 + tolerance)]
    return int(ok["bed_height_cm"].idxmin())
