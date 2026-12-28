import numpy as np
import pytest
from src.evaluate import compute_metrics


def test_compute_metrics_perfect_forecast():
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([100.0, 200.0, 300.0])
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["MAE"] == pytest.approx(0.0)
    assert metrics["RMSE"] == pytest.approx(0.0)
    assert metrics["MAPE"] == pytest.approx(0.0)
    assert metrics["sMAPE"] == pytest.approx(0.0)


def test_compute_metrics_known_values():
    y_true = np.array([100.0, 100.0])
    y_pred = np.array([110.0, 90.0])
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["MAE"] == pytest.approx(10.0)
    assert metrics["RMSE"] == pytest.approx(10.0)
    assert metrics["MAPE"] == pytest.approx(10.0)


def test_compute_metrics_returns_all_keys():
    y_true = np.array([100.0, 200.0])
    y_pred = np.array([110.0, 190.0])
    metrics = compute_metrics(y_true, y_pred)
    assert set(metrics.keys()) == {"MAE", "RMSE", "MAPE", "sMAPE", "Accuracy"}
