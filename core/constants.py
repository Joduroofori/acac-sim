"""Physical constants and water property correlations.

Internal unit convention used throughout ACAC-SIM's numerical engine
---------------------------------------------------------------------
length            m
time              s
volumetric flow   m^3/s
liquid conc. C    mg/L   (numerically identical to g/m^3)
solid loading q   mg/g
bulk density rho_b g/L   (0.40 g/cm^3 = 400 g/L)  -> rho_b*q has units mg/L
dispersion D_ax   m^2/s  (superficial convention, see models/transport_pde.py)
viscosity mu      Pa s
fluid density rho kg/m^3

With these choices every term of the column mass balance has units of
mg L^-1 s^-1 (= g m^-3 s^-1), so no hidden conversion factors are needed.
"""
from __future__ import annotations

import math

G = 9.80665  # m/s^2, standard gravity
R_GAS = 8.314462618  # J/(mol K)
ZERO_CELSIUS = 273.15  # K


def water_density(T_celsius: float) -> float:
    """Density of air-free liquid water at 1 atm [kg/m^3].

    Kell (1975) correlation, J. Chem. Eng. Data 20(1):97-105, valid 0-150 C.
    """
    T = T_celsius
    num = (999.83952 + 16.945176 * T - 7.9870401e-3 * T**2
           - 46.170461e-6 * T**3 + 105.56302e-9 * T**4 - 280.54253e-12 * T**5)
    return num / (1.0 + 16.879850e-3 * T)


def water_viscosity(T_celsius: float) -> float:
    """Dynamic viscosity of liquid water [Pa s].

    Vogel-type equation mu = A exp(B / (T - C)) with A = 0.02939 mPa s,
    B = 507.88 K, C = 149.3 K (T in K). Agrees with tabulated values to
    within about 1 % between 0 and 100 C (0.890 mPa s at 25 C).
    """
    T = T_celsius + ZERO_CELSIUS
    return 0.02939e-3 * math.exp(507.88 / (T - 149.3))
