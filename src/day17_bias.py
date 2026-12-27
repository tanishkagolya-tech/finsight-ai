import pandas as pd

for s in ["btc", "eth"]:
    d = pd.read_csv(f"reports/day17_forecasts_{s}.csv", index_col=0, parse_dates=True)
    d = d.iloc[500:].dropna(subset=["target", "ewma", "garch"])
    d = d[d.index < "2025-11-01"]          # final period ko haath nahi lagana
    print(s, "| mean target", round(d["target"].mean(), 4),
          "| mean ewma", round(d["ewma"].mean(), 4),
          "| mean garch", round(d["garch"].mean(), 4))
    print("   share of origins where forecast < target: ewma",
          round((d["ewma"] < d["target"]).mean(), 2),
          "| garch", round((d["garch"] < d["target"]).mean(), 2))