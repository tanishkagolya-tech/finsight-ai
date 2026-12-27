import json
import os
import sys
import numpy as np
import pandas as pd

CUTOFF = "2025-11-01"
RESULT = "reports/day19_final_results.json"
if os.path.exists(RESULT) and "--force" not in sys.argv:
    print("The final period was already scored once. See", RESULT, "- not running again.")
    sys.exit()


def qlike_each(true_vol, pred_vol):
    v = np.maximum(true_vol ** 2, 1e-10)
    h = np.maximum(pred_vol ** 2, 1e-10)
    return v / h - np.log(v / h) - 1


def block_ci(diff, L=10, B=2000, seed=42):
    """Block bootstrap (overlapping windows ke liye): mean ka 95% interval."""
    rng = np.random.default_rng(seed)
    n = len(diff)
    k = int(np.ceil(n / L))
    means = np.empty(B)
    for i in range(B):
        st = rng.integers(0, n - L + 1, k)
        idx = (st[:, None] + np.arange(L)[None, :]).ravel()[:n]
        means[i] = diff[idx].mean()
    return np.percentile(means, [2.5, 97.5])


models = ["ewma", "ewma_adj", "xgb", "garch", "gjr", "roll_30d"]
rule_challengers = ["garch", "ewma_adj", "xgb"]     # rule mein sirf ye teen; gjr aur roll_30d sirf reference
res = {}

for sym in ["btc", "eth"]:
    a = pd.read_csv(f"reports/day17_forecasts_{sym}.csv", index_col=0, parse_dates=True)
    b = pd.read_csv(f"reports/day18_forecasts_{sym}.csv", index_col=0, parse_dates=True)
    print("=" * 66)
    print(sym.upper(), "| sanity: max |EWMA(day17) - EWMA(day18)| =",
          float((a["ewma"] - b["ewma"]).abs().max()))
    d = a[["target", "roll_30d", "ewma", "garch", "gjr"]].join(b[["ewma_adj", "xgb"]], how="inner").dropna()
    fin = d[d.index >= CUTOFF]
    print(f"FINAL origins: {fin.index.min().date()} to {fin.index.max().date()} | {len(fin)} origins | "
          f"mean target {fin['target'].mean():.4f} (dev period mean was higher/lower: see Day 17-18)")

    base_ql = qlike_each(fin["target"].values, fin["ewma"].values)
    rows, res[sym] = [], {}
    for m in models:
        e = fin["target"].values - fin[m].values
        ql = qlike_each(fin["target"].values, fin[m].values)
        r = {"RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))),
             "QLIKE": float(ql.mean()),
             "bias": float(fin[m].mean() / fin["target"].mean()),
             "below_target": float((fin[m] < fin["target"]).mean())}
        res[sym][m] = r
        rows.append({"model": m, **{k: round(v, 4) for k, v in r.items()}})
    print(pd.DataFrame(rows).set_index("model").to_string())

    print("\nQLIKE difference vs EWMA (negative = better than EWMA), block-bootstrap 95% interval:")
    for m in rule_challengers + ["gjr", "roll_30d"]:
        diff = qlike_each(fin["target"].values, fin[m].values) - base_ql
        lo, hi = block_ci(diff)
        res[sym][m]["qlike_diff"] = float(diff.mean())
        res[sym][m]["qlike_diff_ci"] = [float(lo), float(hi)]
        tag = "" if m in rule_challengers else "  (reference only)"
        print(f"   {m:9s} {diff.mean():+.4f}   [{lo:+.4f}, {hi:+.4f}]{tag}")

print("=" * 66)
print("DECISION RULE (written on Day 18): a challenger replaces EWMA only if its final-period "
      "QLIKE beats EWMA for BOTH BTC and ETH.")
wins = {}
for m in rule_challengers:
    wins[m] = all(res[s][m]["QLIKE"] < res[s]["ewma"]["QLIKE"] for s in ("btc", "eth"))
    print(f"   {m:9s} beats EWMA on QLIKE for both coins: {wins[m]}")
winners = [m for m, w in wins.items() if w]
print("\nOUTCOME:", ("EWMA remains the volatility model." if not winners
                     else "challenger(s) satisfying the rule: " + ", ".join(winners)))
json.dump({"results": res, "wins": wins, "winners": winners}, open(RESULT, "w"), indent=2)
print("Saved", RESULT)