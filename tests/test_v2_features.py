"""Tests for the v2 additions: Sips/Toth, robust solver, optimiser, friendly units."""
import numpy as np
import pytest

from core import friendly_units as fu
from core.parameters import ColumnParams, IsothermParams, KineticParams, TransportSettings
from models import adsorption_equilibrium as eq
from models import adsorption_kinetics as akin
from simulations import design_optimizer as opt
from simulations.simulation_engine import run_transport


def test_sips_reduces_to_langmuir():
    C = np.array([0.1, 1.0, 10.0])
    a = IsothermParams(model="Sips", q_max=100.0, K_S=0.05, n_S=1.0)
    b = IsothermParams(model="Langmuir", q_max=100.0, K_L=0.05)
    assert np.allclose(eq.q_eq(C, a), eq.q_eq(C, b), rtol=1e-9)


def test_toth_reduces_to_langmuir():
    C = np.array([0.1, 1.0, 10.0])
    a = IsothermParams(model="Toth", q_max=100.0, b_T=1/0.05, t_T=1.0)
    b = IsothermParams(model="Langmuir", q_max=100.0, K_L=0.05)
    assert np.allclose(eq.q_eq(C, a), eq.q_eq(C, b), rtol=1e-9)


@pytest.mark.parametrize("model", ["Sips", "Toth"])
def test_analytic_slope_matches_numeric(model):
    iso = IsothermParams(model=model)
    C = np.array([0.5, 2.0, 20.0]); h = 1e-6
    num = (eq.q_eq(C + h, iso) - eq.q_eq(C - h, iso)) / (2 * h)
    assert np.allclose(eq.dq_dC(C, iso), num, rtol=1e-4)


def test_friendly_units_roundtrip():
    assert fu.pretty_duration(48) .startswith("2")
    assert fu.short_volume(500).endswith("L") and fu.short_volume(5000).endswith("m³")


def test_optimizer_meets_target():
    col, iso, kin = ColumnParams(), IsothermParams(), KineticParams()
    H, _ = opt.min_height_for_target(col, iso, kin, TransportSettings(), 10.0, 0.1)
    assert H is not None and H > 0
    t = opt.breakthrough_time_h(ColumnParams(bed_height_cm=H * 1.03), iso, kin, TransportSettings(), 0.1, cells=60)
    assert t is not None and t >= 10.0
