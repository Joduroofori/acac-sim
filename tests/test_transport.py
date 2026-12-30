import numpy as np
import pytest

from core.parameters import ColumnParams, IsothermParams, KineticParams, TransportSettings
from models.column_geometry import compute_geometry
from models.transport_pde import analytical_linear_equilibrium, simulate
from simulations import simulation_engine as se
from simulations.sensitivity_analysis import grid_convergence


def _benchmark_error(n_cells, Pe=20):
    """Linear isotherm + near-local equilibrium vs. semi-infinite analytical solution
    (third-type inlet). A 3x longer column is simulated and sampled at z = 15 cm so that the
    finite outlet boundary does not influence the comparison."""
    col = ColumnParams(bed_height_cm=45)
    iso = IsothermParams(model="Linear", K_d=0.5)
    s = TransportSettings(n_cells=n_cells, dispersion_mode="Specified Peclet number", peclet_bed=3 * Pe,
                          auto_horizon=False, t_end_h=12, rtol=1e-8, atol=1e-11)
    r = simulate(col, iso, KineticParams(k_LDF=10.0), s)
    g = compute_geometry(col)
    R = 1 + 400 * 0.5 / 0.4
    Cz = np.array([np.interp(0.15, r.z_m, row) for row in r.C]) / col.C0_mg_L
    an = analytical_linear_equilibrium(0.15, r.t_s, g.u_i_m_s, r.info["D_L_m2_s"], R)
    return np.max(np.abs(Cz - an))


def test_analytical_benchmark_converges():
    e1, e2, e3 = _benchmark_error(60), _benchmark_error(120), _benchmark_error(240)
    assert e3 < 5e-4
    assert e1 > e2 > e3
    assert e1 / e2 > 3          # better than first-order convergence


def test_grid_convergence_breakthrough_time():
    df = grid_convergence(ColumnParams(), IsothermParams(), KineticParams(), TransportSettings(), (20, 40, 80, 160))
    ch = df["rel_change_vs_finest_pct"].values
    assert ch[0] > ch[1] > ch[2]
    assert ch[2] < 0.5


def test_limiting_case_no_adsorption_is_tracer():
    """With (almost) no adsorption the 50 % time equals the liquid residence time."""
    col = ColumnParams()
    iso = IsothermParams(model="Linear", K_d=1e-9)
    s = TransportSettings(n_cells=200, auto_horizon=False, t_end_h=0.15, n_output=1501,
                          dispersion_mode="Specified Peclet number", peclet_bed=200)
    r = simulate(col, iso, KineticParams(), s)
    from models.breakthrough import threshold_time_from_curve
    t50 = threshold_time_from_curve(r.t_s, r.C_out / r.C0, 0.5)
    assert t50 == pytest.approx(compute_geometry(col).t_r_s, rel=0.02)


def test_faster_kinetics_sharpens_front():
    col, iso = ColumnParams(), IsothermParams()
    widths = []
    for k in (1e-4, 1e-3):
        r = se.run_transport(col, iso, KineticParams(k_LDF=k), TransportSettings(n_cells=60))
        p10 = se.performance(r, col, iso, 0.1, 0.9)
        widths.append(p10.t_exh_s - p10.t_b_s)
    assert widths[1] < widths[0]


def test_preloaded_bed_breaks_through_earlier():
    col, iso = ColumnParams(), IsothermParams()
    clean = se.performance(se.run_transport(col, iso, KineticParams(), TransportSettings(n_cells=40)), col, iso)
    s = TransportSettings(n_cells=40, initial_loading_fraction=0.5)
    pre = se.run_transport(col, iso, KineticParams(), s)
    assert pre.mass_balance_rel_error < 1e-6
    assert se.performance(pre, col, iso).t_b_s < clean.t_b_s


@pytest.mark.parametrize("method", ["BDF", "Radau", "LSODA"])
def test_solvers_agree(method):
    col, iso = ColumnParams(), IsothermParams()
    r = se.run_transport(col, iso, KineticParams(), TransportSettings(n_cells=40, method=method))
    assert r.success
    t50 = se.performance(r, col, iso, 0.5).t_b_s
    ref = se.performance(se.run_transport(col, iso, KineticParams(), TransportSettings(n_cells=40)), col, iso,
                         0.5).t_b_s
    assert t50 == pytest.approx(ref, rel=1e-3)


def test_reproducible():
    a = se.run_transport(ColumnParams(), IsothermParams(), KineticParams(), TransportSettings(n_cells=30))
    b = se.run_transport(ColumnParams(), IsothermParams(), KineticParams(), TransportSettings(n_cells=30))
    assert np.array_equal(a.C, b.C)
