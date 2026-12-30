import numpy as np
import pytest
from scipy.integrate import trapezoid

from core.parameters import ColumnParams, IsothermParams, KineticParams, TransportSettings
from simulations import simulation_engine as se


@pytest.mark.parametrize("model", ["Langmuir", "Freundlich", "Linear"])
@pytest.mark.parametrize("scheme", ["TVD (van Leer)", "First-order upwind"])
def test_global_mass_balance(model, scheme):
    iso = IsothermParams(model=model)
    res = se.run_transport(ColumnParams(), iso, KineticParams(), TransportSettings(n_cells=40, scheme=scheme))
    assert res.success
    assert res.mass_balance_rel_error < 1e-6


def test_independent_mass_balance_from_outlet_curve():
    """Net removal computed from the outlet curve equals the change in bed inventory."""
    col = ColumnParams()
    res = se.run_transport(col, IsothermParams(), KineticParams(), TransportSettings(n_cells=60, n_output=2001))
    ts = se.time_series(res, col)
    inv = res.M_liquid_mg + res.M_solid_mg
    assert ts["M_ads_mg"][-1] == pytest.approx(inv[-1] - inv[0], rel=2e-3)


def test_area_above_curve_equals_stoichiometric_time():
    col, iso = ColumnParams(), IsothermParams()
    s = TransportSettings(n_cells=80, horizon_factor=3.0, n_output=3001)
    res = se.run_transport(col, iso, KineticParams(), s)
    area = trapezoid(1 - res.C_out / res.C0, res.t_s)
    assert area == pytest.approx(se.stoichiometric_time_s(col, iso), rel=2e-3)


def test_nonnegative_and_bounded():
    res = se.run_transport(ColumnParams(), IsothermParams(), KineticParams(), TransportSettings(n_cells=60))
    assert res.min_C > -1e-6 * res.C0
    assert res.C.max() < res.C0 * (1 + 1e-6)          # no overshoot above feed (TVD scheme)
    assert res.q.min() > -1e-9
    assert res.q.max() <= IsothermParams().q_max * 5 / 6 * (1 + 1e-6)   # q <= q*(C0)


def test_performance_indicators_consistent():
    col, iso = ColumnParams(), IsothermParams()
    res = se.run_transport(col, iso, KineticParams(), TransportSettings())
    p = se.performance(res, col, iso, 0.1, 0.9)
    assert p.t_b_s < p.t_st_s < p.t_exh_s
    assert 0 < p.utilisation_pct < 100
    assert p.LUB_cm == pytest.approx(col.bed_height_cm * (1 - p.t_b_s / p.t_st_s))
    assert p.V_treated_tb_L == pytest.approx(col.flow_mL_min / 1000 * p.t_b_s / 60)
    assert p.q_dyn_mg_g < p.q_star_C0
