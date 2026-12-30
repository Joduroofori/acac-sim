"""Input validation and physical-consistency checks.

Functions return lists of ``Issue`` objects instead of raising, so the UI can
display all problems at once. ``level == "error"`` blocks a simulation;
``"warning"`` is shown but does not block.
"""
from __future__ import annotations

from dataclasses import dataclass

from .parameters import (BreakthroughModelParams, ColumnParams, IsothermParams,
                         KineticParams, TransportSettings)


@dataclass
class Issue:
    level: str      # "error" | "warning"
    field: str
    message: str


class ValidationError(ValueError):
    def __init__(self, issues):
        self.issues = issues
        super().__init__("; ".join(f"{i.field}: {i.message}" for i in issues))


def _range(issues, name, value, lo, hi, unit, hard_lo=None, hard_hi=None):
    if hard_lo is not None and value <= hard_lo:
        issues.append(Issue("error", name, f"must be greater than {hard_lo} {unit} (got {value})."))
        return
    if hard_hi is not None and value >= hard_hi:
        issues.append(Issue("error", name, f"must be less than {hard_hi} {unit} (got {value})."))
        return
    if value < lo or value > hi:
        issues.append(Issue("warning", name,
                            f"{value} {unit} is outside the typical laboratory range {lo}-{hi} {unit}."))


def validate_column(p: ColumnParams) -> list[Issue]:
    iss: list[Issue] = []
    _range(iss, "Column diameter", p.diameter_cm, 0.5, 30, "cm", hard_lo=0)
    _range(iss, "Bed height", p.bed_height_cm, 1, 300, "cm", hard_lo=0)
    _range(iss, "Flow rate", p.flow_mL_min, 0.5, 2000, "mL/min", hard_lo=0)
    _range(iss, "Inlet concentration", p.C0_mg_L, 0.01, 5000, "mg/L", hard_lo=0)
    _range(iss, "Bulk density", p.bulk_density_g_cm3, 0.2, 0.7, "g/cm3", hard_lo=0)
    _range(iss, "Bed porosity", p.porosity, 0.25, 0.60, "-", hard_lo=0, hard_hi=1)
    _range(iss, "Particle diameter", p.particle_diameter_mm, 0.1, 5, "mm", hard_lo=0)
    _range(iss, "Sphericity", p.sphericity, 0.5, 1.0, "-", hard_lo=0)
    if p.sphericity > 1:
        iss.append(Issue("error", "Sphericity", "cannot exceed 1."))
    _range(iss, "Temperature", p.temperature_C, 5, 60, "C", hard_lo=0, hard_hi=100)
    # density consistency: rho_b = (1 - eps) rho_p for a bed of porous particles
    if p.particle_density_g_cm3 > 0:
        implied_eps = 1 - p.bulk_density_g_cm3 / p.particle_density_g_cm3
        if implied_eps <= 0:
            iss.append(Issue("error", "Densities",
                             "bulk density must be smaller than particle (envelope) density."))
        elif abs(implied_eps - p.porosity) > 0.10:
            iss.append(Issue("warning", "Densities",
                             f"rho_b/rho_p implies bed porosity {implied_eps:.2f}, but porosity "
                             f"{p.porosity:.2f} was entered. Check density definitions."))
    if p.diameter_cm * 10 / p.particle_diameter_mm < 10:
        iss.append(Issue("warning", "Wall effects",
                         "column-to-particle diameter ratio < 10: wall channelling may be "
                         "significant and the 1-D plug-flow/dispersion model is less reliable."))
    return iss


def validate_isotherm(p: IsothermParams) -> list[Issue]:
    iss: list[Issue] = []
    if p.model == "Langmuir":
        if p.q_max <= 0: iss.append(Issue("error", "q_max", "must be positive."))
        if p.K_L <= 0: iss.append(Issue("error", "K_L", "must be positive."))
        if p.q_max > 2000:
            iss.append(Issue("warning", "q_max", "exceeds 2000 mg/g, which is nonphysical for most "
                             "activated carbons."))
    elif p.model == "Freundlich":
        if p.K_F <= 0: iss.append(Issue("error", "K_F", "must be positive."))
        if p.n_F <= 0: iss.append(Issue("error", "n", "must be positive."))
        if p.n_F < 1:
            iss.append(Issue("warning", "n", "n < 1 gives an unfavourable (convex) isotherm; "
                             "breakthrough fronts will spread (dispersive front)."))
    elif p.model == "Linear":
        if p.K_d <= 0: iss.append(Issue("error", "K_d", "must be positive."))
    elif p.model == "Sips":
        if p.q_max <= 0: iss.append(Issue("error", "q_max", "must be positive."))
        if p.K_S <= 0: iss.append(Issue("error", "K_S", "must be positive."))
        if not (0.2 <= p.n_S <= 10): iss.append(Issue("error", "n (Sips)", "must lie between 0.2 and 10."))
        if p.q_max > 2000:
            iss.append(Issue("warning", "q_max", "exceeds 2000 mg/g, which is nonphysical for most "
                             "activated carbons."))
    elif p.model == "Toth":
        if p.q_max <= 0: iss.append(Issue("error", "q_max", "must be positive."))
        if p.b_T <= 0: iss.append(Issue("error", "b", "must be positive."))
        if not (0.1 <= p.t_T <= 1.0): iss.append(Issue("error", "t (Toth)", "must lie between 0.1 and 1."))
        if p.q_max > 2000:
            iss.append(Issue("warning", "q_max", "exceeds 2000 mg/g, which is nonphysical for most "
                             "activated carbons."))
    else:
        iss.append(Issue("error", "Isotherm", f"unknown model {p.model}"))
    return iss


def validate_kinetics(k: KineticParams) -> list[Issue]:
    iss = []
    if k.k_LDF <= 0:
        iss.append(Issue("error", "k_LDF", "must be positive."))
    elif k.k_LDF > 1.0:
        iss.append(Issue("warning", "k_LDF", "very fast kinetics (>1 1/s) approach local "
                         "equilibrium and make the ODE system stiff."))
    return iss


def validate_transport(s: TransportSettings) -> list[Issue]:
    iss = []
    if s.n_cells < 10: iss.append(Issue("error", "Cells", "use at least 10 axial cells."))
    if s.n_cells > 800: iss.append(Issue("error", "Cells", "more than 800 cells is not supported "
                                         "interactively (excessive computation)."))
    if s.t_end_h <= 0: iss.append(Issue("error", "Simulation time", "must be positive."))
    if not (0 < s.rtol < 1e-2): iss.append(Issue("error", "rtol", "must lie in (0, 1e-2)."))
    if not (0 < s.atol < 1e-2): iss.append(Issue("error", "atol", "must lie in (0, 1e-2)."))
    if s.dispersion_mode == "Specified Peclet number" and s.peclet_bed <= 0:
        iss.append(Issue("error", "Peclet", "must be positive."))
    if s.dispersion_mode == "Specified D_L" and s.D_L_m2_s <= 0:
        iss.append(Issue("error", "D_L", "must be positive."))
    if not (0 <= s.initial_loading_fraction <= 1):
        iss.append(Issue("error", "Initial loading", "fraction must lie in [0, 1]."))
    if s.initial_C_mg_L < 0:
        iss.append(Issue("error", "Initial concentration", "cannot be negative."))
    return iss


def validate_breakthrough_params(b: BreakthroughModelParams) -> list[Issue]:
    iss = []
    for name, v in [("k_YN", b.k_YN_per_min), ("tau", b.tau_YN_min), ("k_Th", b.k_Th_mL_mg_min),
                    ("q0", b.q0_Th_mg_g), ("k_AB", b.k_AB_L_mg_min), ("N0", b.N0_AB_mg_L)]:
        if v <= 0:
            iss.append(Issue("error", name, "must be positive."))
    if not (0 < b.AB_validity_limit <= 0.5):
        iss.append(Issue("error", "Adams-Bohart limit", "must lie in (0, 0.5]."))
    return iss


def validate_threshold(frac: float) -> list[Issue]:
    if not (0 < frac < 1):
        return [Issue("error", "Breakthrough threshold", "C/C0 threshold must lie strictly between 0 and 1.")]
    return []


def errors(issues: list[Issue]) -> list[Issue]:
    return [i for i in issues if i.level == "error"]


def raise_on_errors(issues: list[Issue]):
    e = errors(issues)
    if e:
        raise ValidationError(e)
