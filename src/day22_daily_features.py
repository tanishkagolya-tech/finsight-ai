import numpy as np
import pandas as pd

art = pd.read_csv("data/news/panel_articles.csv", parse_dates=["published_on"])
sc = pd.read_csv("data/news/finbert_scores.csv")
ps = sc[["p_pos", "p_neg", "p_neu"]].sum(axis=1)
print("Score file: rows", len(sc), "| unique ids", sc["tid"].nunique(), "| missing values", int(sc.isna().sum().sum()),
      "| probabilities sum range", round(float(ps.min()), 3), "to", round(float(ps.max()), 3))
sc = sc.drop_duplicates("tid")
a = art.merge(sc, on="tid", how="left")
print("Articles without a score:", int(a["p_pos"].isna().sum()))
a = a.dropna(subset=["p_pos"])
a["score"] = a["p_pos"] - a["p_neg"]
a["date"] = a["published_on"].dt.normalize()            # assumes UTC (not verified)
a["strong_neg"] = (a["score"] < -0.5).astype(float)     # 0.5 chosen now, not tuned
a["strong_pos"] = (a["score"] > 0.5).astype(float)

g = a.groupby("date")
daily = pd.DataFrame({"n": g.size(), "mean_score": g["score"].mean(), "score_std": g["score"].std(),
                      "neg_share": g["strong_neg"].mean(), "pos_share": g["strong_pos"].mean()})
cal = pd.date_range("2020-01-01", "2024-12-31", freq="D")
daily = daily.reindex(cal)
print("Days with no panel articles:", int(daily["n"].isna().sum()), "of", len(daily))
daily["n"] = daily["n"].fillna(0)
med90 = daily["n"].rolling(90, min_periods=30).median().shift(1)
daily["rel_count"] = (daily["n"] / med90).replace([np.inf, -np.inf], np.nan)
w = daily["n"].rolling(7).sum()
daily["mean_score_7d"] = (daily["n"] * daily["mean_score"].fillna(0)).rolling(7).sum() / w
daily["neg_share_7d"] = (daily["n"] * daily["neg_share"].fillna(0)).rolling(7).sum() / w
daily.index.name = "date"
daily.to_csv("data/news/daily_features.csv")

cols = ["n", "rel_count", "mean_score_7d", "neg_share_7d", "pos_share", "score_std"]
print("\nYearly means of the daily features:")
print(daily.groupby(daily.index.year)[cols].mean().round(3).to_string())
print("\nMissing values per feature (first 120 days are warm-up):")
print(daily[cols].isna().sum().to_string())