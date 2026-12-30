import numpy as np
import pytest

from core.parameters import ColumnParams, IsothermParams
from models import breakthrough as bt
from simulations import simulation_engine as se


def test_yoon_nelson_half_point_and_threshold_inverse():
    assert bt.yoon_nelson(100, 0.05, 100) == pytest.approx(0.5)
    t = bt.yn_threshold_time(0.1, 0.05, 100)
    assert bt.yoon_nelson(t, 0.05, 100) == pytest.approx(0.1)
    assert bt.yn_threshold_time(0.1, 0.001, 10) is None          # would be negative time


def test_thomas_equals_yoon_nelson():
    k, q0, m, Q, C0 = 2e-4, 80.0, 30.0, 0.02, 50.0
    t = np.linspace(0, 5000, 50)
    yn = bt.thomas_to_yoon_nelson(k, q0, m, Q, C0)
    assert np.allclose(bt.thomas(t, k, q0, m, Q, C0), bt.yoon_nelson(t, yn["k_YN"], yn["tau"]))


def test_thomas_dimensionless_argument():
    # k [L/(mg min)] * (q0 m / Q [mg min/L]) is dimensionless; doubling Q halves tau
    a = bt.thomas_threshold_time(0.5, 2e-4, 80, 30, 0.02, 50)
    b = bt.thomas_threshold_time(0.5, 2e-4, 80, 30, 0.04, 50)
    assert a == pytest.approx(2 * b)


def test_adams_bohart_is_initial_limit_of_thomas():
    k, q0, m, Q, C0, Z = 2e-4, 80.0, 30.0, 0.02, 50.0, 15.0
    rho_b = 400.0                       # mg/L per (mg/g): N0 = rho_b q0
    Vb = m / 0.4                        # cm^3 -> u_s = Q/A and Z/u_s = Vb/Q
    A = Vb / Z
    u_s = Q * 1000 / A                  # cm/min
    N0 = rho_b * q0
    t = np.linspace(0, 1500, 30)
    th = bt.thomas(t, k, q0, m, Q, C0)
    ab = bt.adams_bohart(t, k, N0, Z, u_s, C0)
    mask = th < 0.02
    assert np.allclose(ab[mask], th[mask], rtol=0.03)


def test_adams_bohart_validity_mask():
    y = bt.adams_bohart(np.array([0, 1e6]), 1e-4, 1e4, 15, 4, 50, limit=0.15)
    assert np.isfinite(y[0]) and np.isnan(y[1])
    assert bt.ab_threshold_time(0.5, 1e-4, 1e4, 15, 4, 50, 0.15) is None


def test_threshold_from_curve():
    t = np.linspace(0, 10, 101)
    y = t / 10
    assert bt.threshold_time_from_curve(t, y, 0.25) == pytest.approx(2.5)
    assert bt.threshold_time_from_curve(t, y * 0.1, 0.5) is None     # never reached


def test_consistent_params_and_closed_form_times():
    col, iso = ColumnParams(), IsothermParams()
    b = se.consistent_breakthrough_params(col, iso)
    times = se.closed_form_threshold_times(0.5, col, b)
    assert times["Thomas"] == pytest.approx(times["Yoon–Nelson"], rel=1e-9)
