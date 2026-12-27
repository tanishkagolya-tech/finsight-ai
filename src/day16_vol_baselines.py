import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

H = 5          # forecast horizon (days)
START = 500    # pehle 500 din burn-in

conn = sqlite3.connect("data/finsight.db")
prices = pd.read_sql("SELECT * FROM prices", conn, parse_dates=["date"])
conn.close()


def load_returns(symbol):
    c = prices[prices["symbol"] == symbol].set_index("date").sort_index()["close"].iloc[:-1]  # aaj ka adhura din hatao
    return np.log(c).diff().dropna()


def build(r):
    roll_h = r.rolling(H).std()                       # std of r[t-4..t]
    d = pd.DataFrame({"ret": r})
    d["target"] = roll_h.shift(-H)                    # std of r[t+1..t+5]
    d["long_run"] = r.expanding(30).std()
    d["naive_5d"] = roll_h
    d["roll_30d"] = r.rolling(30).std()
    d["ewma"] = np.sqrt((r ** 2).ewm(alpha=0.06, adjust=False).mean())   # lambda = 0.94
    return d


def qlike(true_vol, pred_vol):
    v = np.maximum(true_vol ** 2, 1e-10)
    h = np.maximum(pred_vol ** 2, 1e-10)
    return float(np.mean(v / h - np.log(v / h) - 1))


models = ["long_run", "naive_5d", "roll_30d", "ewma"]
rows = []
for symbol in ["BTC-USD", "ETH-USD"]:
    d = build(load_returns(symbol))
    ev = d.iloc[START:].dropna(subset=["target"] + models)
    print(f"\n{symbol}: evaluation {ev.index.min().date()} to {ev.index.max().date()} | {len(ev)} forecast origins")
    print(f"   target (5-day std): mean {ev['target'].mean():.4f} | median {ev['target'].median():.4f}")
    base_mae = np.mean(np.abs(ev["target"] - ev["long_run"]))
    for m in models:
        err = ev["target"] - ev[m]
        mae = np.mean(np.abs(err))
        rows.append({"symbol": symbol, "model": m,
                     "RMSE": np.sqrt(np.mean(err ** 2)), "MAE": mae,
                     "QLIKE": qlike(ev["target"], ev[m]),
                     "MAE vs long_run %": 100 * (mae / base_mae - 1)})
    if symbol == "BTC-USD":
        fig, ax = plt.subplots(figsize=(11, 4))
        ev["target"].plot(ax=ax, alpha=0.4, label="target (next 5-day std)")
        ev["roll_30d"].plot(ax=ax, label="roll_30d forecast")
        ev["ewma"].plot(ax=ax, label="ewma forecast")
        ax.set_title("BTC: next 5-day volatility vs baseline forecasts")
        ax.legend()
        plt.tight_layout()
        plt.savefig("reports/day16_vol_baselines.png", dpi=120)
        plt.close()

res = pd.DataFrame(rows).set_index(["symbol", "model"])
print("\n", res.round(4).to_string())
res.to_csv("reports/day16_vol_baselines.csv")
print("\nSaved reports/day16_vol_baselines.csv and reports/day16_vol_baselines.png")