"""Tests E1. Lancer depuis backend/ :  python -m pytest tests -v"""
import numpy as np
import pandas as pd
import pytest

from ml.anomaly_detection import detect_anomalies, fit_residual_stats
from ml.evaluate import baseline_naive, baseline_seasonal, mae, rmse, smape
from ml.preprocessing import (
    HORIZON, MODEL_PATH, WINDOW, inverse, prepare_datasets,
)


@pytest.fixture(scope="module")
def series():
    idx = pd.date_range("2020-01-01", periods=24 * 120, freq="h")
    rng = np.random.default_rng(0)
    vals = 1.0 + 0.8 * np.sin(2 * np.pi * (idx.hour - 14) / 24) + rng.normal(0, 0.1, len(idx))
    return pd.Series(vals, index=idx, name="power")


def test_window_shapes(series):
    data, _ = prepare_datasets(series)
    X, y = data["train"]["X"], data["train"]["y"]
    assert X.shape[1:] == (WINDOW, 5)
    assert y.shape[1] == HORIZON


def test_chronological_split_no_leak(series):
    data, _ = prepare_datasets(series)
    b = data["bounds"]
    assert b["train"][1] == b["val"][0] and b["val"][1] == b["test"][0]
    # les cibles du train ne dépassent jamais la fin du train, etc.
    assert data["train"]["t"].max() + HORIZON <= b["train"][1]
    assert data["val"]["t"].min() >= b["val"][0]
    assert data["test"]["t"].min() >= b["test"][0]


def test_scaler_fit_on_train_only(series):
    data, scaler = prepare_datasets(series)
    n_tr = data["bounds"]["train"][1]
    assert scaler.mean_[0] == pytest.approx(series.iloc[:n_tr].mean())


def test_inverse_roundtrip(series):
    _, scaler = prepare_datasets(series)
    x = series.values[:10]
    back = inverse(scaler, scaler.transform(x.reshape(-1, 1)).ravel())
    assert np.allclose(back, x)


def test_metrics_and_baselines():
    y = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert mae(y, y) == 0 and rmse(y, y) == 0 and smape(y, y) == 0
    hist = np.tile(np.arange(48.0), (2, 1))
    assert baseline_naive(hist, 24).shape == (2, 24)
    assert baseline_seasonal(hist, 24)[0, 0] == hist[0, -24]


def test_anomaly_detection_flags_spike():
    rng = np.random.default_rng(1)
    pred = np.ones(500)
    actual = pred + rng.normal(0, 0.1, 500)
    mu, sigma = fit_residual_stats(actual, pred)
    actual[250] += 5
    out = detect_anomalies(actual, pred, mu, sigma, k=4)
    assert out["is_anomaly"].iloc[250]
    assert out["is_anomaly"].sum() <= 3


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="modèle pas encore entraîné")
def test_predict_output():
    from ml.predict import predict, _load
    out = predict([1.0] * _load()[2]["window"], "2010-11-20T23:00:00")
    assert len(out["forecast_kw"]) == HORIZON
    assert all(np.isfinite(out["forecast_kw"])) and min(out["forecast_kw"]) >= 0
    assert out["timestamps"][0].startswith("2010-11-21T00:00")
