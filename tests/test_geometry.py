import math

import pytest

from core import constants
from core.parameters import ColumnParams
from core.validation import validate_column
from models import column_geometry as cg
from models import fluid_dynamics as fd


def test_area_volume_mass_defaults():
    g = cg.compute_geometry(ColumnParams())
    A = math.pi * 2.5**2 / 4                       # cm^2
    assert g.A_m2 * 1e4 == pytest.approx(A, rel=1e-12)
    assert g.Vb_m3 * 1e6 == pytest.approx(A * 15, rel=1e-12)
    assert g.m_c_g == pytest.approx(0.40 * A * 15, rel=1e-12)


def test_ebct_velocities_residence_time():
    g = cg.compute_geometry(ColumnParams())
    Vb_cm3 = math.pi * 2.5**2 / 4 * 15
    assert g.EBCT_s / 60 == pytest.approx(Vb_cm3 / 20, rel=1e-12)
    u_s = 20 / (math.pi * 2.5**2 / 4)              # cm/min
    assert g.u_s_m_s * 6000 == pytest.approx(u_s, rel=1e-12)
    assert g.u_i_m_s == pytest.approx(g.u_s_m_s / 0.4)
    assert g.t_r_s == pytest.approx(0.4 * g.EBCT_s)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        cg.area(0)
    with pytest.raises(ValueError):
        cg.ebct(1.0, 0.0)
    with pytest.raises(ValueError):
        cg.interstitial_velocity(1.0, 1.0)


def test_validation_flags_nonphysical():
    lv = lambda **kw: {i.field for i in validate_column(ColumnParams(**kw)) if i.level == "error"}
    assert "Bed porosity" in lv(porosity=1.0)
    assert "Flow rate" in lv(flow_mL_min=0.0)
    assert "Flow rate" in lv(flow_mL_min=-5.0)
    assert lv() == set()


def test_water_properties():
    assert constants.water_density(25) == pytest.approx(997.05, abs=0.05)
    assert constants.water_density(4) == pytest.approx(999.97, abs=0.05)
    assert constants.water_viscosity(25) == pytest.approx(0.890e-3, rel=0.01)
    assert constants.water_viscosity(20) == pytest.approx(1.002e-3, rel=0.01)


def test_ergun_hand_calculation():
    u, eps, dp, mu, rho = 1e-3, 0.4, 1e-3, 1e-3, 1000.0
    tot, v, i = fd.ergun_pressure_gradient(u, eps, dp, mu, rho, 1.0)
    assert v == pytest.approx(150 * mu * 0.36 * u / (0.064 * dp**2))
    assert i == pytest.approx(1.75 * rho * 0.6 * u**2 / (0.064 * dp))
    assert tot == pytest.approx(v + i)
    # sphericity < 1 increases resistance
    assert fd.ergun_pressure_gradient(u, eps, dp, mu, rho, 0.8)[0] > tot


def test_pressure_drop_increases_with_flow():
    dps = [fd.compute_hydraulics(ColumnParams(flow_mL_min=q)).dP_Pa for q in (10, 20, 40)]
    assert dps[0] < dps[1] < dps[2]


def test_reynolds_definitions():
    p = ColumnParams()
    h = fd.compute_hydraulics(p)
    g = cg.compute_geometry(p)
    assert h.Re_p == pytest.approx(h.rho_kg_m3 * g.u_s_m_s * 1e-3 / h.mu_Pa_s)
    assert h.Re_ergun == pytest.approx(h.Re_p * p.sphericity / (1 - p.porosity))
