"""Serving code for volatility forecasts: EWMA and GARCH(1,1) on daily log returns."""
import warnings

import numpy as np
import pandas as pd
from arch import arch_model

H = 5            # forecast horizon in days
MIN_OBS = 500    # minimum number of daily returns
ALPHA = 0.06     # EWMA with lambda = 0.94
ANNUAL = 365     # crypto trades every day


def to_returns(close) -> pd.Series:
    c = pd.Series(close).astype(float).dropna().sort_index()
    if not isinstance(c.index, pd.DatetimeIndex):
        raise ValueError("The price series needs a date index")
    if c.index.has_duplicates:
        raise ValueError("Duplicate dates in the price series")
    if (c <= 0).any():
        raise ValueError("Prices must be positive")
    return np.log(c).diff().dropna()


def ewma_vol(r: pd.Series, alpha: float = ALPHA) -> float:
    return float(np.sqrt((r ** 2).ewm(alpha=alpha, adjust=False).mean().iloc[-1]))


def garch_vol(r: pd.Series, horizon: int = H) -> dict:
    x = r.values * 100                      # arch works in percent
    am = arch_model(x, mean="Constant", vol="GARCH", p=1, q=1, dist="t")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = am.fit(disp="off")
    var_path = res.forecast(horizon=horizon, reindex=False).variance.values[-1]
    p = res.params
    return {"daily_vol": float(np.sqrt(np.mean(var_path)) / 100),
            "alpha": float(p["alpha[1]"]), "beta": float(p["beta[1]"]),
            "persistence": float(p["alpha[1]"] + p["beta[1]"]),
            "converged": bool(res.convergence_flag == 0)}


def forecast(close, horizon: int = H) -> dict:
    """Typical size of the daily log return over the next `horizon` days (a volatility forecast,
    not a price forecast)."""
    r = to_returns(close)
    if len(r) < MIN_OBS:
        raise ValueError(f"Need at least {MIN_OBS} daily returns, got {len(r)}")
    e = ewma_vol(r)
    g = garch_vol(r, horizon)
    k = float(np.sqrt(ANNUAL))
    return {"as_of": r.index[-1].strftime("%Y-%m-%d"), "n_returns": int(len(r)), "horizon_days": horizon,
            "ewma_daily": e, "ewma_annualized": e * k,
            "garch_daily": g["daily_vol"], "garch_annualized": g["daily_vol"] * k,
            "garch_alpha": g["alpha"], "garch_beta": g["beta"],
            "garch_persistence": g["persistence"], "garch_converged": g["converged"]}