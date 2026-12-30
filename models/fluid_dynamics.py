"""Packed-bed hydraulics: Reynolds numbers, Ergun pressure drop, axial dispersion.

Reynolds-number conventions (several exist; both are reported)
-------------------------------------------------------------
* Particle Reynolds number      Re_p  = rho u_s d_p / mu
  (used by the Chung-Wen dispersion correlation)
* Ergun (modified) Reynolds no. Re_E  = rho u_s (phi d_p) / [mu (1 - eps)]
  Flow is considered laminar (viscous term dominant) for Re_E < ~10 and
  turbulent for Re_E > ~1000. This is NOT a pipe Reynolds number.

Ergun equation
--------------
dP/L = 150 mu (1-eps)^2 u_s / (eps^3 d_e^2) + 1.75 rho (1-eps) u_s^2 / (eps^3 d_e)
with the equivalent diameter d_e = phi d_p (phi = sphericity) to correct for
non-spherical granules (Ergun 1952; Bird, Stewart & Lightfoot, Transport
Phenomena, 2nd ed., sec. 6.4). Assumptions: rigid, randomly packed, uniform
particles; incompressible Newtonian fluid; uniform porosity; no wall effects
(D/d_p > ~10); clean bed. Real pressure losses can be higher because of
packing irregularities, fines, biological or particulate fouling, bed
compaction, wall effects and air binding. The value is the frictional
loss only; hydrostatic head is excluded.

Axial dispersion (Chung & Wen 1968, AIChE J. 14:857)
-----------------------------------------------------
eps * D_L * rho / mu = Re_p / (0.20 + 0.011 Re_p^0.48),  10^-3 < Re_p < 10^3
D_L is the interstitial axial dispersion coefficient.
"""
from __future__ import annotations

from dataclasses import dataclass

from core import constants, units
from core.parameters import ColumnParams, TransportSettings

from .column_geometry import compute_geometry


@dataclass
class Hydraulics:
    rho_kg_m3: float
    mu_Pa_s: float
    Re_p: float
    Re_ergun: float
    dP_Pa: float
    dP_viscous_Pa: float
    dP_inertial_Pa: float
    dP_per_L_Pa_m: float
    regime: str


def ergun_pressure_gradient(u_s, eps, d_p, mu, rho, sphericity=1.0):
    """Return (total, viscous, inertial) pressure gradient [Pa/m]."""
    if not 0 < eps < 1:
        raise ValueError("Porosity must lie in (0, 1)")
    d_e = sphericity * d_p
    visc = 150.0 * mu * (1 - eps) ** 2 * u_s / (eps**3 * d_e**2)
    inert = 1.75 * rho * (1 - eps) * u_s**2 / (eps**3 * d_e)
    return visc + inert, visc, inert


def particle_reynolds(u_s, d_p, mu, rho):
    return rho * u_s * d_p / mu


def ergun_reynolds(u_s, d_p, mu, rho, eps, sphericity=1.0):
    return rho * u_s * sphericity * d_p / (mu * (1 - eps))


def compute_hydraulics(p: ColumnParams) -> Hydraulics:
    g = compute_geometry(p)
    rho = constants.water_density(p.temperature_C)
    mu = constants.water_viscosity(p.temperature_C)
    d_p = units.mm_to_m(p.particle_diameter_mm)
    L = units.cm_to_m(p.bed_height_cm)
    grad, v, i = ergun_pressure_gradient(g.u_s_m_s, p.porosity, d_p, mu, rho, p.sphericity)
    ReE = ergun_reynolds(g.u_s_m_s, d_p, mu, rho, p.porosity, p.sphericity)
    regime = "viscous (laminar)" if ReE < 10 else ("transitional" if ReE < 1000 else "inertial (turbulent)")
    return Hydraulics(rho_kg_m3=rho, mu_Pa_s=mu, Re_p=particle_reynolds(g.u_s_m_s, d_p, mu, rho),
                      Re_ergun=ReE, dP_Pa=grad * L, dP_viscous_Pa=v * L, dP_inertial_Pa=i * L,
                      dP_per_L_Pa_m=grad, regime=regime)


def chung_wen_DL(u_s, d_p, mu, rho, eps):
    """Interstitial axial dispersion coefficient D_L [m^2/s] (Chung & Wen, 1968)."""
    Re = particle_reynolds(u_s, d_p, mu, rho)
    return Re * mu / (eps * rho * (0.20 + 0.011 * Re**0.48))


def dispersion(p: ColumnParams, s: TransportSettings):
    """Return dict with D_L (interstitial), D_ax = eps D_L (superficial convention), Pe and method."""
    g = compute_geometry(p)
    H = units.cm_to_m(p.bed_height_cm)
    rho = constants.water_density(p.temperature_C)
    mu = constants.water_viscosity(p.temperature_C)
    if s.dispersion_mode == "Specified Peclet number":
        D_L = g.u_i_m_s * H / s.peclet_bed
        note = "user-specified bed Peclet number"
    elif s.dispersion_mode == "Specified D_L":
        D_L = s.D_L_m2_s
        note = "user-specified D_L"
    else:
        D_L = chung_wen_DL(g.u_s_m_s, units.mm_to_m(p.particle_diameter_mm), mu, rho, p.porosity)
        note = "Chung-Wen (1968) correlation"
    return {"D_L": D_L, "D_ax": p.porosity * D_L, "Pe": g.u_i_m_s * H / D_L, "method": note}
