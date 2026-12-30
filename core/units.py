"""Unit conversion helpers.

All user-facing inputs are given in laboratory units (cm, mL/min, mg/L,
g/cm^3, mm, C, min, h). These helpers convert them into the internal unit
system documented in core/constants.py.
"""
from __future__ import annotations

# length
def cm_to_m(x): return x * 1e-2
def m_to_cm(x): return x * 1e2
def mm_to_m(x): return x * 1e-3

# volume / flow
def mL_min_to_m3_s(x): return x * 1e-6 / 60.0
def m3_s_to_mL_min(x): return x * 60.0 / 1e-6
def m3_to_L(x): return x * 1e3
def m3_to_mL(x): return x * 1e6
def L_to_m3(x): return x * 1e-3

# density
def g_cm3_to_g_L(x): return x * 1e3
def g_cm3_to_kg_m3(x): return x * 1e3

# time
def s_to_min(x): return x / 60.0
def min_to_s(x): return x * 60.0
def s_to_h(x): return x / 3600.0
def h_to_s(x): return x * 3600.0

# pressure
def Pa_to_kPa(x): return x * 1e-3
def Pa_to_mbar(x): return x * 1e-2

# mass of solute: C [mg/L] * V [m^3] -> mg
def mgL_times_m3_to_mg(c, v): return c * v * 1e3

TIME_UNITS = {"s": 1.0, "min": 60.0, "h": 3600.0}


def to_seconds(value, unit: str):
    return value * TIME_UNITS[unit]


def from_seconds(value, unit: str):
    return value / TIME_UNITS[unit]
