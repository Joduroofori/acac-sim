r"""One-dimensional axial-dispersion / LDF column model (Part VIII).

Governing equations (isothermal, incompressible, constant eps, rho_b, u_s)
--------------------------------------------------------------------------
    eps dC/dt + rho_b dq/dt = d/dz( D_ax dC/dz ) - u_s dC/dz            (1)
    dq/dt = k_LDF ( q*(C) - q )                                        (2)

Units (see core/constants.py): C [mg/L], q [mg/g], rho_b [g/L], t [s], z [m],
u_s [m/s], D_ax [m^2/s]. Every term of (1) is in mg L^-1 s^-1.

Dispersion convention
---------------------
Equation (1) is written per unit TOTAL bed volume with the SUPERFICIAL velocity.
The dispersive flux per unit total cross-section is  -eps D_L dC/dz, so

    D_ax = eps * D_L

where D_L is the usual interstitial (Chung-Wen) dispersion coefficient. Dividing
(1) by eps recovers the familiar interstitial form
    dC/dt + (rho_b/eps) dq/dt = D_L d2C/dz2 - u_i dC/dz.
The bed Peclet number is Pe = u_i H / D_L = u_s H / D_ax.

Boundary conditions (z = 0 at the inlet, flow in +z)
----------------------------------------------------
Inlet  (Danckwerts):   u_s C_f = u_s C(0+) - D_ax dC/dz|0+
       i.e. the TOTAL (advective + dispersive) flux entering the bed equals the
       feed flux u_s C_f. In the finite-volume scheme this is imposed exactly as
       the flux through the inlet face, so no artificial mass source is created.
Outlet (Danckwerts):   dC/dz|H = 0  -> zero dispersive flux at the outlet face;
       the outlet stream concentration is the last cell value.
The physical flow direction (up/down) does not enter the 1-D model (gravity and
density effects are neglected); z is always measured along the flow.

Numerical method
----------------
Method of lines on N equal finite-volume cells. Advective face fluxes use either
first-order upwinding or a second-order TVD reconstruction with the van Leer
limiter (positivity preserving and free of spurious oscillations). Dispersive
fluxes use central differences. The resulting 2N+1 ODEs (C, q and the
cumulative outlet mass) are integrated with SciPy's implicit BDF or Radau
solvers using a supplied Jacobian sparsity pattern (or LSODA).

Because the scheme is written in conservative (flux) form, the discrete total
mass is conserved to solver tolerance; the reported mass-balance error checks
this using an independently integrated outlet-mass state. Negative
concentrations are NEVER clipped from the results; their magnitude is reported
as a diagnostic.
"""
from __future__ import annotations

import time as _time
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix

from core import units
from core.parameters import ColumnParams, IsothermParams, KineticParams, TransportSettings

from . import adsorption_equilibrium as eq
from .column_geometry import compute_geometry
from .fluid_dynamics import dispersion


@dataclass
class TransportResult:
    t_s: np.ndarray
    z_m: np.ndarray
    C: np.ndarray            # (n_t, N) mg/L
    q: np.ndarray            # (n_t, N) mg/g
    C_out: np.ndarray        # (n_t,) mg/L
    C0: float
    M_in_mg: np.ndarray
    M_out_mg: np.ndarray
    M_liquid_mg: np.ndarray
    M_solid_mg: np.ndarray
    mass_balance_rel_error: float
    min_C: float
    success: bool
    message: str
    nfev: int
    njev: int
    runtime_s: float
    info: dict = field(default_factory=dict)

    @property
    def t_min(self):
        return self.t_s / 60.0

    @property
    def t_h(self):
        return self.t_s / 3600.0


def _qstar_fn(iso: IsothermParams, C_lin: float = 0.0):
    if iso.model == "Langmuir":
        qm, K = iso.q_max, iso.K_L
        return lambda C: qm * K * C / (1.0 + K * C)
    if iso.model in ("Freundlich", "Sips", "Toth"):
        # Numerical regularisation: for n > 1 (Freundlich/Sips) or t < 1 (Toth) the slope dq*/dC is infinite
        # at C = 0, which makes the ODE system singular. Below C_lin the isotherm is replaced by the chord
        # q* = q*(C_lin) C / C_lin (a Henry-law segment, continuous at C_lin). C_lin defaults to
        # 1e-3 C0 and is reported in the result info. For C < 0 (round-off) the chord is continued.
        Cs = max(C_lin, 1e-12)
        qs = float(eq.q_eq(Cs, iso))
        return lambda C: np.where(C > Cs, eq.q_eq(np.maximum(C, Cs), iso), qs * C / Cs)
    if iso.model == "Linear":
        Kd = iso.K_d
        return lambda C: Kd * C
    raise ValueError(iso.model)


def _sparsity(N):
    n = 2 * N + 1
    S = lil_matrix((n, n), dtype=int)
    for i in range(N):
        for j in range(max(0, i - 2), min(N, i + 2)):
            S[i, j] = 1
        S[i, N + i] = 1
        S[N + i, i] = 1
        S[N + i, N + i] = 1
    S[2 * N, N - 1] = 1
    return S.tocsr()


def build_rhs(N, dz, eps, rho_b, u_s, D_ax, k_ldf, C_feed, qstar, scheme, Q_m3_s):
    tvd = scheme.startswith("TVD")
    F = np.empty(N + 1)

    def rhs(t, y):
        C = y[:N]
        q = y[N:2 * N]
        dqdt = k_ldf * (qstar(C) - q)
        # face fluxes F[j] at face j (j = 0 inlet ... N outlet), per unit total area, mg L^-1 m s^-1
        F[0] = u_s * C_feed
        diff = C[1:] - C[:-1]                       # C_j - C_{j-1}, faces 1..N-1
        Cf = C[:-1].copy()                          # first-order upwind face values
        if tvd and N > 2:
            a = C[1:-1] - C[:-2]                    # upstream gradient for faces 2..N-1
            b = diff[1:]
            prod = a * b
            denom = a + b
            slope = np.where(prod > 0, 2.0 * prod / np.where(denom == 0, 1.0, denom), 0.0)
            Cf[1:] += 0.5 * slope
        F[1:N] = u_s * Cf - D_ax * diff / dz
        F[N] = u_s * C[-1]
        dCdt = (-(F[1:] - F[:-1]) / dz - rho_b * dqdt) / eps
        dMout = Q_m3_s * C[-1] * 1e3                # mg/s
        return np.concatenate([dCdt, dqdt, [dMout]])

    return rhs


def simulate(col: ColumnParams, iso: IsothermParams, kin: KineticParams,
             s: TransportSettings, t_eval_s=None) -> TransportResult:
    g = compute_geometry(col)
    disp = dispersion(col, s)
    N = int(s.n_cells)
    H = units.cm_to_m(col.bed_height_cm)
    dz = H / N
    z = (np.arange(N) + 0.5) * dz
    eps = col.porosity
    rho_b = units.g_cm3_to_g_L(col.bulk_density_g_cm3)
    C_lin = s.freundlich_linear_below_frac * col.C0_mg_L
    qstar = _qstar_fn(iso, C_lin)
    C0 = col.C0_mg_L
    t_end = units.h_to_s(s.t_end_h)
    if t_eval_s is None:
        t_eval_s = np.linspace(0.0, t_end, int(s.n_output))

    C_init = np.full(N, s.initial_C_mg_L)
    q_init = np.full(N, s.initial_loading_fraction * float(eq.q_eq(C0, iso)))
    y0 = np.concatenate([C_init, q_init, [0.0]])

    rhs = build_rhs(N, dz, eps, rho_b, g.u_s_m_s, disp["D_ax"], kin.k_LDF, C0, qstar,
                    s.scheme, g.Q_m3_s)
    kwargs = dict(method=s.method, t_eval=t_eval_s, rtol=s.rtol, atol=s.atol)
    if s.method in ("BDF", "Radau"):
        kwargs["jac_sparsity"] = _sparsity(N)
    # limit the first step so the inlet transient is resolved
    kwargs["first_step"] = min(g.t_r_s / N, t_end / 10)
    t0 = _time.perf_counter()
    with np.errstate(over="ignore", invalid="ignore"):   # benign overflow inside SciPy's num_jac step scaling
        sol = solve_ivp(rhs, (0.0, t_end), y0, **kwargs)
    runtime = _time.perf_counter() - t0

    Y = sol.y.T
    C = Y[:, :N]
    q = Y[:, N:2 * N]
    Mout = Y[:, 2 * N]
    t = sol.t
    A = g.A_m2
    # inventories in mg: conc [mg/L] * volume [m^3] * 1e3 L/m^3
    M_liq = eps * C.sum(axis=1) * dz * A * 1e3
    M_sol = rho_b * q.sum(axis=1) * dz * A * 1e3
    M_in = g.Q_m3_s * C0 * t * 1e3
    initial = M_liq[0] + M_sol[0]
    resid = M_in - Mout - (M_liq + M_sol - initial)
    denom = max(float(M_in[-1]), 1e-30)
    mb_err = float(np.max(np.abs(resid)) / denom) if len(t) > 1 else 0.0

    info = {"dz_m": dz, "N": N, "D_L_m2_s": disp["D_L"], "D_ax_m2_s": disp["D_ax"],
            "Pe_bed": disp["Pe"], "dispersion_method": disp["method"], "scheme": s.scheme,
            "method": s.method, "rtol": s.rtol, "atol": s.atol,
            "cell_Peclet": g.u_s_m_s * dz / disp["D_ax"],
            "numerical_diffusion_upwind_m2_s": g.u_s_m_s * dz / 2.0}
    if iso.model in ("Freundlich", "Sips", "Toth"):
        info["freundlich_linear_below_mg_L"] = C_lin
    return TransportResult(t_s=t, z_m=z, C=C, q=q, C_out=C[:, -1], C0=C0, M_in_mg=M_in,
                           M_out_mg=Mout, M_liquid_mg=M_liq, M_solid_mg=M_sol,
                           mass_balance_rel_error=mb_err, min_C=float(C.min()),
                           success=bool(sol.success), message=str(sol.message),
                           nfev=int(sol.nfev), njev=int(getattr(sol, "njev", 0)),
                           runtime_s=runtime, info=info)


# ---------------------------------------------------------------------------
# Analytical benchmark: linear isotherm, local equilibrium, semi-infinite column,
# flux-type (third-type) inlet condition. van Genuchten & Alves (1982), USDA
# Tech. Bull. 1661, solution A2 (no decay/production). In interstitial terms:
#   R dc/dt = D d2c/dx2 - v dc/dx,  R = 1 + rho_b K_d / eps
# ---------------------------------------------------------------------------
def analytical_linear_equilibrium(x, t, v, D, R):
    from scipy.special import erfc, erfcx
    t = np.asarray(t, float)
    out = np.zeros_like(t)
    m = t > 0
    tt = t[m]
    s = 2.0 * np.sqrt(D * R * tt)
    a = (R * x - v * tt) / s
    b = (R * x + v * tt) / s
    term1 = 0.5 * erfc(a)
    term2 = np.sqrt(v**2 * tt / (np.pi * D * R)) * np.exp(-a**2)
    # exp(v x / D) erfc(b) = exp(v x/D - b^2) erfcx(b)
    term3 = 0.5 * (1 + v * x / D + v**2 * tt / (D * R)) * np.exp(v * x / D - b**2) * erfcx(b)
    out[m] = term1 + term2 - term3
    return out
