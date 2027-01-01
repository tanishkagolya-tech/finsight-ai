import sqlite3
import time
import warnings
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
H, START, REFIT, FIRST = 5, 500, 20, 100
CUT = "2023-12-31"            # 2024 ka koi price is script mein load nahi hota
NEWS = ["rel_count", "mean_score_7d", "neg_share_7d", "pos_share", "score_std"]
N_PLACEBO = 6

conn = sqlite3.connect("data/finsight.db")
prices = pd.read_sql("SELECT * FROM prices", conn, parse_dates=["date"])
conn.close()
news = pd.read_csv("data/news/daily_features.csv", index_col=0, parse_dates=True)[NEWS]


def load_returns(symbol):
    c = prices[prices["symbol"] == symbol].set_index("date").sort_index()["close"].iloc[:-1]
    r = np.log(c).diff().dropna()
    return r[r.index <= CUT]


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


def shuffle_blocks(arr, seed, block=30):
    rng = np.random.default_rng(seed)
    starts = list(range(0, len(arr), block))
    parts = [arr[starts[i]: starts[i] + block] for i in rng.permutation(len(starts))]
    return np.vstack(parts)


for symbol in ["BTC-USD", "ETH-USD"]:
    t0 = time.time()
    print("=" * 70)
    print(symbol, "- running (several minutes) ...", flush=True)
    r = load_returns(symbol)
    n = len(r)
    ew = np.sqrt((r ** 2).ewm(alpha=0.06, adjust=False).mean())
    target = r.rolling(H).std().shift(-H)
    y = (target / ew).values
    ewv = ew.values
    F0 = make_features(r, ew)

    news_lag = news.shift(1).reindex(r.index)       # primary: news through day t-1
    news_same = news.reindex(r.index)                # secondary: news through day t
    # leakage checks
    for d in ["2021-06-01", "2022-03-15", "2023-09-30"]:
        prev = pd.Timestamp(d) - pd.Timedelta(days=1)
        assert np.allclose(news_lag.loc[d].values, news.loc[prev].values, equal_nan=True), "lag check failed"
    assert news_lag.index.max() <= pd.Timestamp(CUT), "2024 data leaked in"
    assert np.isfinite(news_lag.values[FIRST:]).all(), "missing news features after warm-up"
    F1 = pd.concat([F0, news_lag], axis=1)
    F1s = pd.concat([F0, news_same], axis=1)
    assert (F0.notna().all(axis=1).values[FIRST:] == F1.notna().all(axis=1).values[FIRST:]).all()
    print("Checks passed: lag-1 news equals the previous day's features; no 2024 data loaded; "
          "no missing news features after warm-up; M0 and M1 train on the same rows.")

    f0 = walk_forward(F0, y, ewv, n)
    f1 = walk_forward(F1, y, ewv, n)
    f1s = walk_forward(F1s, y, ewv, n)
    plc = []
    for s in range(N_PLACEBO):
        Nm = news_lag.values.copy()
        Nm[FIRST:] = shuffle_blocks(Nm[FIRST:], seed=100 + s)
        Fp = pd.concat([F0, pd.DataFrame(Nm, index=r.index, columns=NEWS)], axis=1)
        plc.append(walk_forward(Fp, y, ewv, n))

    d = pd.DataFrame({"target": target.values, "ewma": ewv, "m0": f0, "m1": f1, "m1_same": f1s}, index=r.index)
    for s, p in enumerate(plc):
        d[f"p{s}"] = p
    ev = d.iloc[START:].dropna()
    print(f"Exploration origins: {ev.index.min().date()} to {ev.index.max().date()} | {len(ev)} origins")

    try:
        old = pd.read_csv(f"reports/day18_forecasts_{symbol[:3].lower()}.csv", index_col=0, parse_dates=True)["xgb"]
        com = ev.index.intersection(old.dropna().index)
        rel = float(np.max(np.abs(ev.loc[com, "m0"] - old.loc[com]) / old.loc[com]))
        print(f"Check: M0 re-run vs Day 18 saved XGBoost forecasts on {len(com)} origins: "
              f"max relative difference {rel:.2e}  (about 0 means the same model)")
    except Exception as e:
        print("Day 18 comparison skipped:", e)

    t = ev["target"].values
    rows = []
    for name in ["ewma", "m0", "m1", "m1_same"]:
        e = t - ev[name].values
        rows.append({"model": name, "RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)),
                     "QLIKE": qlike_each(t, ev[name].values).mean()})
    tab = pd.DataFrame(rows).set_index("model")
    print(tab.round(4).to_string())

    q0 = qlike_each(t, ev["m0"].values)
    q0m = q0.mean()
    for name, label in [("m1", "M1 lag-1 (primary)"), ("m1_same", "M1 same-day (secondary)")]:
        diff = qlike_each(t, ev[name].values) - q0
        lo, hi = block_ci(diff)
        print(f"{label}: QLIKE change vs M0 {100 * diff.mean() / q0m:+.2f}% | mean difference {diff.mean():+.4f} "
              f"(block-bootstrap 95% {lo:+.4f} to {hi:+.4f}) | 3% of M0's QLIKE = {0.03 * q0m:.4f}")
    pch = [100 * (qlike_each(t, ev[f"p{s}"].values).mean() - q0m) / q0m for s in range(N_PLACEBO)]
    print(f"Placebo (news shuffled in 30-day blocks, {N_PLACEBO} shuffles): QLIKE change vs M0 "
          f"min {min(pch):+.2f}% | median {np.median(pch):+.2f}% | max {max(pch):+.2f}%")
    print(f"Elapsed: {(time.time() - t0) / 60:.1f} min")