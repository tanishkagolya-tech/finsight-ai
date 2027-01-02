import sys
sys.path.insert(0, ".")
import sqlite3

import numpy as np
import pandas as pd

from fincore import vol

conn = sqlite3.connect("data/finsight.db")
prices = pd.read_sql("SELECT * FROM prices", conn, parse_dates=["date"])
conn.close()

for symbol in ["BTC-USD", "ETH-USD"]:
    close = prices[prices["symbol"] == symbol].set_index("date").sort_index()["close"].iloc[:-1]
    r = vol.to_returns(close)
    d17 = pd.read_csv(f"reports/day17_forecasts_{symbol[:3].lower()}.csv", index_col=0, parse_dates=True)
    print("=" * 66)
    print(symbol)
    # EWMA: same formula, should match exactly
    diffs = []
    for b in [500, 1000, 1500, 2000, 2400]:
        D = r.index[b]
        diffs.append(abs(vol.ewma_vol(r.iloc[: b + 1]) - d17.loc[D, "ewma"]))
    print("EWMA: max absolute difference vs Day 17 saved values:", f"{max(diffs):.2e}")
    # GARCH: refit origins of Day 17 (500, 520, ...): same window, same model
    rows = []
    for b in [500, 700, 1000, 1400, 1800]:
        D = r.index[b]
        new = vol.garch_vol(r.iloc[: b + 1])["daily_vol"]
        old = d17.loc[D, "garch"]
        rows.append({"origin": D.date(), "day17": round(old, 5), "serving": round(new, 5),
                     "rel diff %": round(100 * (new - old) / old, 2)})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    print("GARCH: max |relative difference| %:", round(float(t["rel diff %"].abs().max()), 2))