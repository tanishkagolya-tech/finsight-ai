import glob
import pandas as pd

path = sorted(glob.glob("data/news/**/*.csv", recursive=True))[0]
news = pd.read_csv(path, usecols=["published_on", "title", "source", "categories", "tags"],
                   parse_dates=["published_on"])
print("File:", path)
print("Rows:", len(news), "| missing title:", int(news["title"].isna().sum()),
      "| missing date:", int(news["published_on"].isna().sum()))
print("Date range:", news["published_on"].min(), "to", news["published_on"].max())
print("\nRows per year:\n", news["published_on"].dt.year.value_counts().sort_index().to_string())

n = news[(news["published_on"] >= "2020-01-01") & (news["published_on"] < "2025-01-01")].copy()
n = n.dropna(subset=["title"])
n["date"] = n["published_on"].dt.normalize()
n["year"] = n["published_on"].dt.year

print("\n--- Study window 2020-01-01 to 2024-12-31:", len(n), "articles ---")
cal = pd.date_range("2020-01-01", "2024-12-31", freq="D")
daily = n.groupby("date").size().reindex(cal, fill_value=0)
print("Articles per day: min", int(daily.min()), "| median", int(daily.median()),
      "| mean", round(daily.mean(), 1), "| max", int(daily.max()))
print("Days with zero articles:", int((daily == 0).sum()), "of", len(daily))
print("Median articles per day by year:\n", daily.groupby(daily.index.year).median().to_string())
daily.rename("n_articles").to_csv("reports/day20_news_daily_counts.csv")

print("\nDistinct sources by year:\n", n.groupby("year")["source"].nunique().to_string())
top = n["source"].value_counts().head(6).index
share = pd.crosstab(n["year"], n["source"], normalize="index")[top].round(2)
print("\nShare of articles from the top 6 sources, by year:\n", share.to_string())

low = n["title"].str.lower().str.strip()
print("\nDuplicate titles:", round(float(low.duplicated().mean()), 3), "of articles")
print("Most common titles:\n", low.value_counts().head(5).to_string())

rel = n["title"].str.contains(r"\b(?:bitcoin|btc|ethereum|ether|eth)\b", case=False, regex=True)
print("\nShare of titles mentioning BTC/ETH, by year:\n", rel.groupby(n["year"]).mean().round(2).to_string())
print("Title length (characters): median", int(n["title"].str.len().median()),
      "| 90th percentile", int(n["title"].str.len().quantile(0.9)))

hour = n["published_on"].dt.hour.value_counts(normalize=True).sort_index().round(3)
print("\nShare of articles by hour of day (a weak hint about the time zone):\n", hour.to_string())
print("Share with a timestamp of exactly 00:00:00 (date-only records):",
      round(float((n["published_on"].dt.time == pd.Timestamp("00:00:00").time()).mean()), 3))