import sqlite3
import warnings
import numpy as np
import pandas as pd
from arch import arch_model

warnings.filterwarnings("ignore")

H, START, REFIT = 5, 500, 20      # horizon, burn-in, har 20 din mein refit
CUTOFF = "2025-11-01"             # iske baad ke origins Day 19 ke liye reserved

conn = sqlite3.connect("data/finsight.db")
prices = pd.read_sql("SELECT * FROM prices", conn, parse_dates=["date"])
conn.close()


def load_returns(symbol):
    c = prices[prices["symbol"] == symbol].set_index("date").sort_index()["close"].iloc[:-1]
    return np.log(c).diff().dropna()


def baselines(r):
    roll_h = r.rolling(H).std()
    d = pd.DataFrame({"ret": r})
    d["target"] = roll_h.shift(-H)
    d["roll_30d"] = r.rolling(30).std()
    d["ewma"] = np.sqrt((r ** 2).ewm(alpha=0.06, adjust=False).mean())
    return d


def qlike(true_vol, pred_vol):
    v = np.maximum(true_vol ** 2, 1e-10)
    h = np.maximum(pred_vol ** 2, 1e-10)
    return float(np.mean(v / h - np.log(v / h) - 1))


def fit_params(x, gjr):
    am = arch_model(x, mean="Constant", vol="GARCH", p=1, o=1 if gjr else 0, q=1, dist="t")
    p = am.fit(disp="off").params
    return dict(mu=p["mu"], omega=p["omega"], alpha=p["alpha[1]"],
                gamma=p["gamma[1]"] if gjr else 0.0, beta=p["beta[1]"])


def garch_forecasts(r, gjr):
    """Walk-forward: har REFIT din par expanding window se refit; beech mein params fixed,
    variance roz naye data se update hoti hai. Origin t par sirf data[:t+1] use hota hai."""
    x = r.values * 100            # arch percent scale pasand karta hai
    n = len(x)
    out = np.full(n, np.nan)
    last = None
    for b in range(START, n - H, REFIT):
        pr = fit_params(x[: b + 1], gjr)
        last = pr
        end = min(b + REFIT, n - H)
        eps = x[:end] - pr["mu"]
        persist = pr["alpha"] + pr["gamma"] / 2 + pr["beta"]
        uncond = pr["omega"] / (1 - persist) if persist < 0.9999 else x[: b + 1].var()
        s2 = np.empty(end + 1)
        s2[0] = x[: b + 1].var()
        for i in range(end):
            neg = 1.0 if eps[i] < 0 else 0.0
            s2[i + 1] = pr["omega"] + (pr["alpha"] + pr["gamma"] * neg) * eps[i] ** 2 + pr["beta"] * s2[i]
        for t in range(b, end):
            v = [uncond + persist ** k * (s2[t + 1] - uncond) for k in range(H)]
            out[t] = np.sqrt(np.mean(v)) / 100
    return pd.Series(out, index=r.index), last


models = ["roll_30d", "ewma", "garch", "gjr"]
for symbol in ["BTC-USD", "ETH-USD"]:
    print("=" * 60)
    print(symbol, "- fitting (this takes a few minutes) ...", flush=True)
    r = load_returns(symbol)
    d = baselines(r)
    d["garch"], pg = garch_forecasts(r, gjr=False)
    d["gjr"], pj = garch_forecasts(r, gjr=True)
    d.to_csv(f"reports/day17_forecasts_{symbol[:3].lower()}.csv")   # saare origins, Day 19 ke liye

    ev = d.iloc[START:].dropna(subset=["target"] + models)
    dev = ev[ev.index < CUTOFF]
    print(f"DEV origins: {dev.index.min().date()} to {dev.index.max().date()} | {len(dev)} origins "
          f"({len(ev) - len(dev)} final-period origins saved, not shown)")

    base_mae = np.mean(np.abs(dev["target"] - dev["ewma"]))
    rows = []
    for m in models:
        e = dev["target"] - dev[m]
        rows.append({"model": m, "RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)),
                     "QLIKE": qlike(dev["target"], dev[m]),
                     "MAE vs ewma %": 100 * (np.mean(np.abs(e)) / base_mae - 1)})
    print(pd.DataFrame(rows).set_index("model").round(4).to_string())

    ae = lambda m: (dev["target"] - dev[m]).abs()
    print("\nShare of origins where the model has a smaller absolute error than EWMA:")
    for m in ["garch", "gjr", "roll_30d"]:
        print(f"   {m:9s} {(ae(m) < ae('ewma')).mean():.2f}")

    print("\nMAE by year (dev):")
    print(pd.DataFrame({m: ae(m).groupby(dev.index.year).mean() for m in ["ewma", "garch", "gjr"]}).round(4).to_string())

    for name, p in [("GARCH", pg), ("GJR-GARCH", pj)]:
        pers = p["alpha"] + p["gamma"] / 2 + p["beta"]
        print(f"\nLast refit {name}: alpha {p['alpha']:.3f} | gamma {p['gamma']:.3f} | beta {p['beta']:.3f} | persistence {pers:.3f}")
print("\nSaved reports/day17_forecasts_btc.csv and day17_forecasts_eth.csv")