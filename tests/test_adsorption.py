import numpy as np
import pytest

from core.parameters import IsothermParams
from models import adsorption_equilibrium as eq
from models import adsorption_kinetics as kin


def test_langmuir_limits():
    assert eq.langmuir(0, 100, 0.1) == 0
    assert eq.langmuir(1e9, 100, 0.1) == pytest.approx(100, rel=1e-6)
    assert eq.langmuir(10, 100, 0.1) == pytest.approx(50)      # K_L C = 1 -> q = q_max/2


def test_freundlich_and_linear():
    assert eq.freundlich(32, 2, 5) == pytest.approx(2 * 2)
    assert eq.linear(4, 1.5) == pytest.approx(6)


def test_derivative_matches_finite_difference():
    for model in ("Langmuir", "Freundlich", "Linear"):
        p = IsothermParams(model=model)
        C = 7.0
        h = 1e-6
        fd = (eq.q_eq(C + h, p) - eq.q_eq(C - h, p)) / (2 * h)
        assert eq.dq_dC(C, p) == pytest.approx(fd, rel=1e-5)


def test_isotherm_fit_recovers_parameters():
    C = np.linspace(1, 150, 12)
    q = eq.langmuir(C, 120, 0.05)
    r = eq.fit_isotherm(C, q, "Langmuir")
    assert r["params"]["q_max"] == pytest.approx(120, rel=1e-4)
    assert r["params"]["K_L"] == pytest.approx(0.05, rel=1e-4)
    q2 = eq.freundlich(C, 15, 3)
    r2 = eq.fit_isotherm(C, q2, "Freundlich")
    assert r2["params"]["n_F"] == pytest.approx(3, rel=1e-4)


def test_ldf_analytical_solution_satisfies_ode():
    t = np.linspace(0, 1e4, 2001)
    q = kin.ldf_uptake_constant_qstar(t, 50, 5e-4)
    dqdt = np.gradient(q, t)
    assert np.allclose(dqdt[5:-5], kin.ldf_rate(q, 50, 5e-4)[5:-5], rtol=1e-3)


def test_glueckauf():
    assert kin.glueckauf_kldf(1e-10, 1e-3) == pytest.approx(15 * 1e-10 / (0.5e-3) ** 2)


def test_batch_pso_fit():
    t = np.linspace(1, 300, 20)
    q = kin.pso(t, 40, 0.002)
    r = kin.fit_batch_kinetics(t, q, "PSO")
    assert r["qe"] == pytest.approx(40, rel=1e-3)
