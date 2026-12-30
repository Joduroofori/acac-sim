"""Everyday-unit helpers and plain-language sanity checks for non-specialist users.

The numerical engine works in laboratory units (cm, mL/min, mg/L). This module converts the
units people actually use (L/min, m3/h, ug/L, kg of carbon, ...) into those and produces short,
jargon-free warnings about inputs that are unusual or physically doubtful.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .parameters import ColumnParams

FLOW_UNITS = {"mL/min": 1.0, "L/min": 1000.0, "L/hour": 1000.0 / 60.0, "m³/hour": 1e6 / 60.0}
CONC_UNITS = {"mg/L (ppm)": 1.0, "µg/L (ppb)": 1e-3, "g/m³": 1.0}
LENGTH_UNITS = {"cm": 1.0, "m": 100.0, "mm": 0.1, "inch": 2.54}
VOLUME_UNITS = {"L": 1.0, "m³": 1000.0, "US gallons": 3.785411784}


def flow_to_mL_min(value, unit):
    return value * FLOW_UNITS[unit]


def conc_to_mg_L(value, unit):
    return value * CONC_UNITS[unit]


def length_to_cm(value, unit):
    return value * LENGTH_UNITS[unit]


def pretty_duration(hours: float) -> str:
    """'3.5 hours', '2.1 days', '5 weeks' ... in everyday words."""
    if hours is None or not math.isfinite(hours):
        return "—"
    if hours < 1:
        return f"{hours * 60:.0f} minutes"
    if hours < 48:
        return f"{hours:.1f} hours" if hours < 10 else f"{hours:.0f} hours"
    days = hours / 24
    if days < 21:
        return f"{days:.1f} days" if days < 10 else f"{days:.0f} days"
    if days < 120:
        return f"{days / 7:.1f} weeks"
    return f"{days / 30.4:.1f} months"


def short_volume(litres: float) -> str:
    """Compact volume for number cards."""
    if litres is None or not math.isfinite(litres):
        return "—"
    return f"{litres:,.0f} L" if litres < 1000 else f"{litres / 1000:,.1f} m³"


def pretty_volume(litres: float) -> str:
    if litres is None or not math.isfinite(litres):
        return "—"
    if litres < 1000:
        return f"{litres:,.0f} litres"
    return f"{litres / 1000:,.1f} m³ ({litres:,.0f} litres)" if litres < 1e5 else f"{litres / 1000:,.0f} m³"


def pretty_mass_g(grams: float) -> str:
    if grams < 1000:
        return f"{grams:,.0f} g"
    return f"{grams / 1000:,.2f} kg"


def pretty_conc(mg_L: float) -> str:
    return f"{mg_L * 1000:,.0f} µg/L" if mg_L < 0.1 else f"{mg_L:,.3g} mg/L"


@dataclass
class Note:
    level: str     # "good" | "info" | "warn" | "bad"
    text: str


def friendly_checks(col: ColumnParams, g, hyd) -> list[Note]:
    """Plain-language checks on a filter design. ``g`` is Geometry, ``hyd`` is Hydraulics."""
    out: list[Note] = []
    ebct_min = g.EBCT_s / 60
    if ebct_min < 1:
        out.append(Note("bad", f"Water spends only {ebct_min:.1f} minute(s) in the carbon. That is very short; "
                               "the carbon will not have time to grab much. Consider a taller filter or less flow."))
    elif ebct_min < 5:
        out.append(Note("warn", f"Contact time is {ebct_min:.1f} minutes. Many water filters aim for roughly "
                                "5–20 minutes so the carbon has time to work."))
    else:
        out.append(Note("good", f"Contact time of {ebct_min:.1f} minutes gives the carbon time to work."))
    vel_m_h = g.u_s_m_s * 3600
    if vel_m_h > 30:
        out.append(Note("warn", f"Water moves through at {vel_m_h:.0f} m/hour, which is fast. Above about "
                                "20–30 m/h, performance usually drops and pressure rises."))
    if col.bed_height_cm / col.diameter_cm < 1.0:
        out.append(Note("warn", "The filter is wider than it is tall. Water may take shortcuts through the "
                                "carbon, so real performance could be worse than predicted."))
    if g.D_over_dp < 10:
        out.append(Note("warn", "The grains are large compared to the tube width, so water can channel along "
                                "the wall. The model is less reliable here."))
    if hyd.dP_Pa > 1e5:
        out.append(Note("warn", f"Pushing water through needs about {hyd.dP_Pa / 1e5:.1f} bar of pressure, which "
                                "is high for a simple gravity or small-pump filter."))
    elif hyd.dP_Pa > 2e4:
        out.append(Note("info", f"Pressure needed to push the water through: about {hyd.dP_Pa / 1000:.0f} kPa."))
    return out
