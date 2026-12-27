import glob
import pandas as pd

path = sorted(glob.glob("data/news/**/*.csv", recursive=True))[0]
n = pd.read_csv(path, usecols=["published_on", "title", "source"], parse_dates=["published_on"])
n = n.dropna(subset=["title"])
n = n[(n["published_on"] >= "2020-01-01") & (n["published_on"] < "2025-01-01")]
n["year"] = n["published_on"].dt.year
years = [2020, 2021, 2022, 2023, 2024]

tab = pd.crosstab(n["source"], n["year"])[years]
tab["total"] = tab.sum(axis=1)
stable = tab[tab[years].min(axis=1) >= 200].sort_values("total", ascending=False)
print("Sources with at least 200 articles in EVERY year 2020-2024:")
print(stable.to_string())
print("\nNumber of such sources:", len(stable),
      "| share of all study-window articles:", round(stable["total"].sum() / len(n), 3))
print("Their share of each year's articles:")
print((stable[years].sum() / tab[years].sum()).round(2).to_string())

for s in ["coinotag", "cointurken"]:
    sub = n[n["source"] == s]
    foreign = sub["title"].apply(lambda t: any(c.isalpha() and ord(c) > 127 for c in t)).mean()
    print(f"\n{s}: {len(sub)} articles | titles with non-English letters: {foreign:.2f}")
    print(sub["title"].sample(min(6, len(sub)), random_state=1).to_string(index=False))