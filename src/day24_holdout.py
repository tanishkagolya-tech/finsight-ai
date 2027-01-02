import json
import os
import sys
import sqlite3
import time
import warnings
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
RESULT = "reports/day24_holdout_results.json"
if os.path.exists(RESULT) and "--force" not in sys.argv:
    print("The holdout was already scored once. See", RESULT, "- not running again.")
    sys.exit()

H, START, REFIT, FIRST = 5, 500, 20, 100
END = "2024-12-31"
HO_START, HO_END = "2024-01-01", "2024-12-26"
NEWS = ["rel_count", "mean_score_7d", "neg_share_7d", "pos_share", "score_std"]

conn = sqlite3.connect("data/finsight.db")
prices = pd.read_sql("SELECT * FROM prices", conn, parse_dates=["date"])
conn.close()
news = pd.read_csv("data/news/daily_features.csv", index_col=0, parse_dates=True)[NEWS]


def load_returns(symbol):
    c = prices[prices["symbol"] == symbol].set_index("date").sort_index()["close"].iloc[:-1]
    r = np.log(c).diff().dropna()
    return r[r.index <= END]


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


def walk_forward(F, y, ewv, n):
    out = np.full(n, np.nan)
    ok = F.notna().all(axis=1).values
    for b in range(START, n - H, REFIT):
        tr = np.arange(FIRST, b - H + 1)          # sirf wo origins jinka target b tak poora ho chuka hai
        tr = tr[np.isfinite(y[tr]) & ok[tr]]
        m = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=10, tree_method="hist",
                         n_jobs=-1, random_state=42)
        m.fit(F.iloc[tr], y[tr])
        idx = np.arange(b, min(b + REFIT, n - H))
        out[idx] = ewv[idx] * np.maximum(m.predict(F.iloc[idx]), 0.1)
    return out


def qlike_each(true_vol, pred_vol):
    v = np.maximum(true_vol ** 2, 1e-10)
    h = np.maximum(pred_vol ** 2, 1e-10)
    return v / h - np.log(v / h) - 1


def block_ci(diff, L=10, B=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(diff)
    k = int(np.ceil(n / L))
    means = np.empty(B)
    for i in range(B):
        st = rng.integers(0, n - L + 1, k)
        means[i] = diff[(st[:, None] + np.arange(L)[None, :]).ravel()[:n]].mean()
    return np.percentile(means, [2.5, 97.5])


res, verdicts = {}, {}
for symbol in ["BTC-USD", "ETH-USD"]:
    t0 = time.time()
    print("=" * 72)
    print(symbol, "- running (a few minutes) ...", flush=True)
    r = load_returns(symbol)
    n = len(r)
    ew = np.sqrt((r ** 2).ewm(alpha=0.06, adjust=False).mean())
    target = r.rolling(H).std().shift(-H)
    y = (target / ew).values
    ewv = ew.values
    F0 = make_features(r, ew)
    news_lag = news.shift(1).reindex(r.index)         # primary: news through day t-1
    news_same = news.reindex(r.index)                  # secondary: news through day t
    for dte in ["2021-06-01", "2023-09-30", "2024-03-15", "2024-12-20"]:
        prev = pd.Timestamp(dte) - pd.Timedelta(days=1)
        assert np.allclose(news_lag.loc[dte].values, news.loc[prev].values, equal_nan=True), "lag check failed"
    assert np.isfinite(news_lag.values[FIRST:]).all(), "missing news features after warm-up"
    F1 = pd.concat([F0, news_lag], axis=1)
    F1s = pd.concat([F0, news_same], axis=1)

    d = pd.DataFrame({"target": target.values, "ewma": ewv,
                      "m0": walk_forward(F0, y, ewv, n),
                      "m1": walk_forward(F1, y, ewv, n),
                      "m1_same": walk_forward(F1s, y, ewv, n)}, index=r.index)
    ho = d.loc[HO_START:HO_END].dropna()
    print(f"Holdout origins: {ho.index.min().date()} to {ho.index.max().date()} | {len(ho)} origins")
    assert len(ho) == 361, "unexpected number of holdout origins"
    old = pd.read_csv(f"reports/day18_forecasts_{symbol[:3].lower()}.csv", index_col=0, parse_dates=True)["xgb"]
    com = ho.index.intersection(old.dropna().index)
    rel = float(np.max(np.abs(ho.loc[com, "m0"] - old.loc[com]) / old.loc[com]))
    print(f"Check: M0 vs Day 18 saved XGBoost forecasts on {len(com)} holdout origins: max relative difference {rel:.2e}")

    t = ho["target"].values
    rows = []
    for name in ["ewma", "m0", "m1", "m1_same"]:
        e = t - ho[name].values
        rows.append({"model": name, "RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)),
                     "QLIKE": qlike_each(t, ho[name].values).mean()})
    print(pd.DataFrame(rows).set_index("model").round(4).to_string())

    q0 = qlike_each(t, ho["m0"].values)
    out = {"n": len(ho), "m0_vs_day18_rel": rel}
    for name, label in [("m1", "PRIMARY  M1 lag-1"), ("m1_same", "secondary M1 same-day")]:
        diff = qlike_each(t, ho[name].values) - q0
        lo, hi = block_ci(diff)
        pct = 100 * diff.mean() / q0.mean()
        out[name] = {"pct": float(pct), "mean_diff": float(diff.mean()), "ci": [float(lo), float(hi)]}
        print(f"{label}: QLIKE change vs M0 {pct:+.2f}% | mean difference {diff.mean():+.4f} "
              f"(95% block-bootstrap {lo:+.4f} to {hi:+.4f}) | 3% of M0's QLIKE = {0.03 * q0.mean():.4f}")
    p = out["m1"]
    out["margin_ok"] = bool(p["pct"] <= -3.0)
    out["ci_below_zero"] = bool(p["ci"][1] < 0)
    verdicts[symbol] = out["margin_ok"] and out["ci_below_zero"]
    print(f"Rule for {symbol}: margin (at most -3%) {out['margin_ok']} | interval entirely below zero "
          f"{out['ci_below_zero']} -> {'PASS' if verdicts[symbol] else 'FAIL'}")
    res[symbol] = out
    print(f"Elapsed: {(time.time() - t0) / 60:.1f} min")

print("=" * 72)
print("DECISION RULE (Day 22): adopt M1 only if BOTH coins pass both conditions.")
adopt = all(verdicts.values())
print("OUTCOME:", "M1 ADOPTED" if adopt else "M1 NOT ADOPTED")
json.dump({"results": res, "verdicts": verdicts, "adopt": adopt}, open(RESULT, "w"), indent=2)
print("Saved", RESULT)