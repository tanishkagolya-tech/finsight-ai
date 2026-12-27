import sqlite3
import warnings
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

H, START, REFIT, FIRST = 5, 500, 20, 100   # horizon, burn-in, refit interval, pehla training origin
CUTOFF = "2025-11-01"                       # iske baad ke origins Day 19 ke liye reserved

conn = sqlite3.connect("data/finsight.db")
prices = pd.read_sql("SELECT * FROM prices", conn, parse_dates=["date"])
conn.close()


def load_returns(symbol):
    c = prices[prices["symbol"] == symbol].set_index("date").sort_index()["close"].iloc[:-1]
    return np.log(c).diff().dropna()


def qlike(true_vol, pred_vol):
    v = np.maximum(true_vol ** 2, 1e-10)
    h = np.maximum(pred_vol ** 2, 1e-10)
    return float(np.mean(v / h - np.log(v / h) - 1))


def make_features(r, ew):
    f = pd.DataFrame(index=r.index)
    ew_fast = np.sqrt((r ** 2).ewm(alpha=0.2, adjust=False).mean())
    f["fast_ratio"] = ew_fast / ew
    for w in [5, 10, 30, 90]:
        f[f"std{w}_ratio"] = r.rolling(w).std() / ew
    for k in range(3):
        f[f"abs_r{k}"] = r.abs().shift(k) / ew
    f["ret0"] = r / ew
    f["min5"] = r.rolling(5).min() / ew
    f["neg_share10"] = (r < 0).rolling(10).mean()
    f["level"] = ew / r.expanding(90).std()
    return f


for symbol in ["BTC-USD", "ETH-USD"]:
    print("=" * 60)
    print(symbol, "- walk-forward fitting ...", flush=True)
    r = load_returns(symbol)
    n = len(r)
    ew = np.sqrt((r ** 2).ewm(alpha=0.06, adjust=False).mean())
    target = r.rolling(H).std().shift(-H)
    F = make_features(r, ew)
    y = (target / ew).values
    ewv = ew.values

    xgb_f = np.full(n, np.nan)
    adj_f = np.full(n, np.nan)
    last_model = None
    for b in range(START, n - H, REFIT):
        tr = np.arange(FIRST, b - H + 1)           # sirf wo origins jinka target b tak poora ho chuka hai
        ok = np.isfinite(y[tr]) & F.iloc[tr].notna().all(axis=1).values
        tr = tr[ok]
        m = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=10, tree_method="hist",
                         n_jobs=-1, random_state=42)
        m.fit(F.iloc[tr], y[tr])
        last_model = m
        idx = np.arange(b, min(b + REFIT, n - H))
        xgb_f[idx] = ewv[idx] * np.maximum(m.predict(F.iloc[idx]), 0.1)
        adj_f[idx] = ewv[idx] * np.median(y[tr])

    d = pd.DataFrame({"target": target, "ewma": ew, "ewma_adj": adj_f, "xgb": xgb_f}, index=r.index)
    d.to_csv(f"reports/day18_forecasts_{symbol[:3].lower()}.csv")   # saare origins, Day 19 ke liye

    models = ["ewma", "ewma_adj", "xgb"]
    ev = d.iloc[START:].dropna()
    dev = ev[ev.index < CUTOFF]
    print(f"DEV origins: {dev.index.min().date()} to {dev.index.max().date()} | {len(dev)} origins "
          f"({len(ev) - len(dev)} final-period origins saved, not shown)")

    base = np.mean(np.abs(dev["target"] - dev["ewma"]))
    rows = []
    for mname in models:
        e = dev["target"] - dev[mname]
        rows.append({"model": mname, "RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)),
                     "QLIKE": qlike(dev["target"], dev[mname]),
                     "MAE vs ewma %": 100 * (np.mean(np.abs(e)) / base - 1)})
    print(pd.DataFrame(rows).set_index("model").round(4).to_string())

    ae = lambda mname: (dev["target"] - dev[mname]).abs()
    print("\nShare of origins with a smaller absolute error than EWMA:")
    for mname in ["ewma_adj", "xgb"]:
        print(f"   {mname:9s} {(ae(mname) < ae('ewma')).mean():.2f}")
    print("   xgb vs ewma_adj:", round(float((ae('xgb') < ae('ewma_adj')).mean()), 2))

    print("\nBias (mean forecast / mean target) and share of origins with forecast < target:")
    for mname in models:
        print(f"   {mname:9s} {dev[mname].mean() / dev['target'].mean():.2f} | {(dev[mname] < dev['target']).mean():.2f}")

    print("\nMAE by year (dev):")
    print(pd.DataFrame({mname: ae(mname).groupby(dev.index.year).mean() for mname in models}).round(4).to_string())

    imp = pd.Series(last_model.feature_importances_, index=F.columns).sort_values(ascending=False)
    print("\nTop 5 features (last refit, gain):", ", ".join(f"{k} {v:.2f}" for k, v in imp.head(5).items()))
print("\nSaved reports/day18_forecasts_btc.csv and day18_forecasts_eth.csv")