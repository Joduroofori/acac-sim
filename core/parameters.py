"""Parameter containers.

Every parameter carries a *source classification* so that the user
interface and reports can distinguish values that are

* ``assumed``     - illustrative / hypothetical defaults chosen by the software,
* ``user``        - entered by the user (treated as assumed unless measured),
* ``measured``    - taken from an uploaded experimental dataset,
* ``fitted``      - estimated by regression,
* ``calculated``  - derived from other parameters by an implemented equation.

All defaults in this file are HYPOTHETICAL ILLUSTRATIVE VALUES. They are not
properties of any real carbon or contaminant.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Literal

Source = Literal["assumed", "user", "measured", "fitted", "calculated"]


@dataclass
class ColumnParams:
    """Column geometry, packing and operating conditions (lab units)."""
    diameter_cm: float = 2.5
    bed_height_cm: float = 15.0
    flow_mL_min: float = 20.0
    C0_mg_L: float = 50.0
    bulk_density_g_cm3: float = 0.40
    particle_density_g_cm3: float = 0.67   # apparent (envelope) particle density, illustrative
    porosity: float = 0.40                 # bed (inter-particle) void fraction
    particle_diameter_mm: float = 1.0
    sphericity: float = 0.80               # illustrative for granular carbon
    temperature_C: float = 25.0
    flow_direction: str = "Downward"
    contaminant_name: str = "Generic contaminant (hypothetical)"
    sources: dict = field(default_factory=lambda: {
        "diameter_cm": "assumed", "bed_height_cm": "assumed", "flow_mL_min": "assumed",
        "C0_mg_L": "assumed", "bulk_density_g_cm3": "assumed",
        "particle_density_g_cm3": "assumed", "porosity": "assumed",
        "particle_diameter_mm": "assumed", "sphericity": "assumed",
        "temperature_C": "assumed"})


@dataclass
class IsothermParams:
    """Equilibrium model parameters.

    Langmuir:   q* = q_max K_L C / (1 + K_L C)      q_max [mg/g], K_L [L/mg]
    Freundlich: q* = K_F C^(1/n)                     K_F [(mg/g)(L/mg)^(1/n)], n [-]
    Linear:     q* = K_d C                           K_d [L/g]
    Sips:       q* = q_max (K_S C)^(1/n_S) / (1 + (K_S C)^(1/n_S))     K_S [L/mg], n_S [-]
    Toth:       q* = q_max C / (b_T + C^t_T)^(1/t_T)                   b_T [(mg/L)^t_T], t_T [-]
    """
    model: str = "Langmuir"
    q_max: float = 100.0
    K_L: float = 0.10
    K_F: float = 20.0
    n_F: float = 2.5
    K_d: float = 1.5
    K_S: float = 0.05      # Sips affinity [L/mg]
    n_S: float = 1.5       # Sips heterogeneity exponent [-]
    b_T: float = 10.0      # Toth constant [(mg/L)^t_T]
    t_T: float = 0.7       # Toth heterogeneity exponent [-]
    source: Source = "assumed"


@dataclass
class KineticParams:
    """Linear-driving-force coefficient k_LDF [1/s]."""
    k_LDF: float = 5.0e-4
    source: Source = "assumed"


@dataclass
class TransportSettings:
    """Numerical and dispersion settings of the 1-D column model."""
    dispersion_mode: str = "Chung-Wen correlation"   # or "Specified Peclet number" / "Specified D_L"
    peclet_bed: float = 50.0          # Pe = u_i H / D_L  (only for the Peclet mode)
    D_L_m2_s: float = 1.0e-6          # interstitial dispersion coefficient (only for D_L mode)
    n_cells: int = 60
    scheme: str = "TVD (van Leer)"    # or "First-order upwind"
    method: str = "BDF"
    rtol: float = 1e-6
    atol: float = 1e-9
    t_end_h: float = 60.0
    auto_horizon: bool = True         # t_end = horizon_factor x stoichiometric time
    horizon_factor: float = 1.6
    n_output: int = 401
    initial_loading_fraction: float = 0.0   # q(z,0) = f q*(C_init) for a pre-loaded bed
    initial_C_mg_L: float = 0.0             # C(z,0)
    freundlich_linear_below_frac: float = 1e-3   # Henry-law regularisation below this C/C0 (Freundlich only)


@dataclass
class BreakthroughModelParams:
    """Parameters of the simplified (closed-form) breakthrough models."""
    k_YN_per_min: float = 0.010
    tau_YN_min: float = 2400.0
    k_Th_mL_mg_min: float = 0.20      # mL/(mg min)
    q0_Th_mg_g: float = 83.3
    k_AB_L_mg_min: float = 2.0e-4     # L/(mg min)
    N0_AB_mg_L: float = 33000.0       # mg per L of bed
    AB_validity_limit: float = 0.15   # C/C0 upper limit for the Adams-Bohart approximation
    source: Source = "assumed"


def to_json(*objs) -> str:
    return json.dumps({type(o).__name__: asdict(o) for o in objs}, indent=2)


def from_json(text: str) -> dict:
    """Return a dict of parameter objects reconstructed from JSON."""
    data = json.loads(text)
    classes = {c.__name__: c for c in (ColumnParams, IsothermParams, KineticParams,
                                         TransportSettings, BreakthroughModelParams)}
    out = {}
    for name, values in data.items():
        if name in classes:
            cls = classes[name]
            allowed = cls.__dataclass_fields__.keys()
            out[name] = cls(**{k: v for k, v in values.items() if k in allowed})
    return out
