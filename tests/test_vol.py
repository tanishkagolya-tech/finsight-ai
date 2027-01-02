import numpy as np
import pandas as pd
import pytest

from fincore import vol


def make_close(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    omega, a, b = 8e-6, 0.08, 0.90
    s2, r = 4e-4, np.empty(n)
    for i in range(n):
        r[i] = np.sqrt(s2) * rng.standard_normal()
        s2 = omega + a * r[i] ** 2 + b * s2
    idx = pd.date_range("2020-01-01", periods=n + 1, freq="D")
    return pd.Series(100 * np.exp(np.r_[0.0, np.cumsum(r)]), index=idx)


def test_returns_are_log_differences():
    c = pd.Series([100.0, 110.0, 99.0], index=pd.date_range("2024-01-01", periods=3))
    assert np.allclose(vol.to_returns(c).values, np.log([1.1, 0.9]))


def test_ewma_of_constant_size_returns():
    r = pd.Series([0.02, -0.02] * 200, index=pd.date_range("2020-01-01", periods=400))
    assert vol.ewma_vol(r) == pytest.approx(0.02, rel=1e-9)


def test_forecast_structure_and_range():
    f = vol.forecast(make_close())
    assert f["n_returns"] == 1500 and f["horizon_days"] == 5
    assert 0.005 < f["ewma_daily"] < 0.08
    assert 0.005 < f["garch_daily"] < 0.08
    assert f["ewma_annualized"] == pytest.approx(f["ewma_daily"] * np.sqrt(365))
    assert 0.5 < f["garch_persistence"] < 1.05


def test_forecasts_react_to_a_shock():
    c = make_close()
    shocked = pd.concat([c, pd.Series([c.iloc[-1] * 0.8], index=[c.index[-1] + pd.Timedelta(days=1)])])
    before, after = vol.forecast(c), vol.forecast(shocked)
    assert after["garch_daily"] > before["garch_daily"]
    assert after["ewma_daily"] > before["ewma_daily"]


def test_too_short_series_raises():
    with pytest.raises(ValueError):
        vol.forecast(make_close(n=100))


def test_nonpositive_price_raises():
    c = make_close(n=600)
    c.iloc[10] = -1.0
    with pytest.raises(ValueError):
        vol.forecast(c)


def test_unsorted_input_gives_same_result():
    c = make_close(n=600)
    a, b = vol.forecast(c), vol.forecast(c.sample(frac=1.0, random_state=1))
    assert a["garch_daily"] == pytest.approx(b["garch_daily"])
    assert a["ewma_daily"] == pytest.approx(b["ewma_daily"])