from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.parameters import ColumnParams, IsothermParams, KineticParams, TransportSettings
from models import breakthrough as bt
from models.column_geometry import compute_geometry
from simulations import parameter_estimation as pe

DATA = Path(__file__).resolve().parents[1] / "data" / "example_datasets" / "SYNTHETIC_demo_breakthrough.csv"


def test_yoon_nelson_recovers_noise_free_parameters():
    t = np.linspace(0, 4000, 60)
    y = bt.yoon_nelson(t, 0.01, 2400)
    f = pe.fit_yoon_nelson(t, y)
    assert f["success"]
    assert f["params"]["k_YN"] == pytest.approx(0.01, rel=1e-4)
    assert f["params"]["tau"] == pytest.approx(2400, rel=1e-5)


def test_thomas_recovers_parameters_with_noise():
    rng = np.random.default_rng(1)
    m, Q, C0 = 29.45, 0.02, 50.0
    t = np.linspace(0, 4000, 80)
    y = bt.thomas(t, 2e-4, 83.3, m, Q, C0) + rng.normal(0, 0.01, t.size)
    f = pe.fit_thomas(t, y, m, Q, C0)
    assert f["params"]["k_Th"] == pytest.approx(2e-4, rel=0.05)
    assert f["params"]["q0"] == pytest.approx(83.3, rel=0.01)
    assert f["metrics"]["R2"] > 0.99


def test_adams_bohart_requires_initial_region_points():
    t = np.linspace(0, 100, 10)
    f = pe.fit_adams_bohart(t, np.full(10, 0.6), 15, 4, 50)
    assert not f["success"]


def test_metrics():
    m = pe.metrics([1, 2, 3], [1, 2, 4], 1)
    assert m["RMSE"] == pytest.approx(np.sqrt(1 / 3))
    assert m["MAE"] == pytest.approx(1 / 3)
    assert m["R2"] == pytest.approx(1 - 1 / 2)


def test_dataset_validation_reports_without_deleting():
    df = pd.DataFrame({"t": [0, 10, 5, 5, 20], "cin": [50, 50, 50, 50, 50], "cout": [0, -1, 2, 2, None]})
    issues = pe.validate_dataset(df, "t", "cin", "cout")
    kinds = {i.kind for i in issues}
    assert {"negative values", "missing values", "unsorted time", "duplicate rows"} <= kinds
    assert len(df) == 5          # nothing removed


def test_pde_fit_recovers_synthetic_truth():
    df = pd.read_csv(DATA, comment="#")
    d, C0 = pe.prepare(df, "time_min", "C_in_mg_L", "C_out_mg_L", "min")
    col = ColumnParams(C0_mg_L=C0)
    f = pe.fit_transport_model(d.t_min, d.y, col, IsothermParams(), KineticParams(k_LDF=1e-3),
                               TransportSettings(), fit_qmax=True)
    assert f["success"]
    # synthetic truth: k_LDF = 3e-4 1/s, q_max = 100 mg/g
    assert f["params"]["k_LDF"] == pytest.approx(3e-4, rel=0.15)
    assert f["params"]["q_max"] == pytest.approx(100, rel=0.02)
