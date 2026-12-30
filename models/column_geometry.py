"""Column geometry and bed-property calculations (Part IV, eqs 4.2-4.8).

Density definitions (do not confuse them)
-----------------------------------------
* skeletal (true) density   rho_s : mass / volume of carbon solid only (excludes all pores)
* particle (envelope) density rho_p : mass / volume of particle incl. internal pores
* bulk (packed-bed) density rho_b : mass / total bed volume incl. inter-particle voids
  rho_b = (1 - eps) rho_p, where eps is the inter-particle (bed) porosity.
The column mass balance uses rho_b because q is per mass of carbon and the
balance is written per unit total bed volume.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from core import units
from core.parameters import ColumnParams


@dataclass
class Geometry:
    A_m2: float          # cross-sectional area
    Vb_m3: float         # packed-bed volume
    m_c_g: float         # carbon mass
    Q_m3_s: float        # volumetric flow
    EBCT_s: float        # empty bed contact time
    u_s_m_s: float       # superficial velocity
    u_i_m_s: float       # interstitial velocity
    t_r_s: float         # nominal liquid residence time
    D_over_dp: float     # column-to-particle diameter ratio

    def as_table(self):
        """Rows (quantity, symbol, value, unit, classification) for display in lab units."""
        return [
            ("Cross-sectional area", "A", self.A_m2 * 1e4, "cm²"),
            ("Packed-bed volume", "V_b", self.Vb_m3 * 1e6, "cm³"),
            ("Carbon mass", "m_c", self.m_c_g, "g"),
            ("Empty bed contact time", "EBCT", self.EBCT_s / 60, "min"),
            ("Superficial velocity", "u_s", self.u_s_m_s * 100 * 60, "cm/min"),
            ("Superficial velocity (hydraulic loading)", "u_s", self.u_s_m_s * 3600, "m/h"),
            ("Interstitial velocity", "u_i", self.u_i_m_s * 100 * 60, "cm/min"),
            ("Nominal liquid residence time", "t_r", self.t_r_s / 60, "min"),
            ("Column / particle diameter ratio", "D/d_p", self.D_over_dp, "-"),
        ]


def area(D_m: float) -> float:
    """A = pi D^2 / 4  [m^2]"""
    if D_m <= 0:
        raise ValueError("Diameter must be positive")
    return math.pi * D_m**2 / 4.0


def bed_volume(A_m2: float, H_m: float) -> float:
    """V_b = A H  [m^3]"""
    return A_m2 * H_m


def carbon_mass(rho_b_g_L: float, Vb_m3: float) -> float:
    """m_c = rho_b V_b [g] with rho_b in g/L and V_b in m^3."""
    return rho_b_g_L * Vb_m3 * 1e3


def ebct(Vb_m3: float, Q_m3_s: float) -> float:
    """EBCT = V_b / Q [s]"""
    if Q_m3_s <= 0:
        raise ValueError("Flow rate must be positive")
    return Vb_m3 / Q_m3_s


def superficial_velocity(Q_m3_s: float, A_m2: float) -> float:
    """u_s = Q / A [m/s]"""
    return Q_m3_s / A_m2


def interstitial_velocity(u_s: float, eps: float) -> float:
    """u_i = u_s / eps [m/s] (uniform porosity)"""
    if not 0 < eps < 1:
        raise ValueError("Porosity must lie in (0, 1)")
    return u_s / eps


def residence_time(eps: float, Vb_m3: float, Q_m3_s: float) -> float:
    """t_r = eps V_b / Q [s]: ideal hydraulic residence time of liquid in the voids."""
    return eps * Vb_m3 / Q_m3_s


def compute_geometry(p: ColumnParams) -> Geometry:
    D = units.cm_to_m(p.diameter_cm)
    H = units.cm_to_m(p.bed_height_cm)
    Q = units.mL_min_to_m3_s(p.flow_mL_min)
    A = area(D)
    Vb = bed_volume(A, H)
    mc = carbon_mass(units.g_cm3_to_g_L(p.bulk_density_g_cm3), Vb)
    us = superficial_velocity(Q, A)
    return Geometry(A_m2=A, Vb_m3=Vb, m_c_g=mc, Q_m3_s=Q, EBCT_s=ebct(Vb, Q),
                    u_s_m_s=us, u_i_m_s=interstitial_velocity(us, p.porosity),
                    t_r_s=residence_time(p.porosity, Vb, Q),
                    D_over_dp=p.diameter_cm * 10 / p.particle_diameter_mm)
