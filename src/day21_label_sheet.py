import pandas as pd

PANEL = ["newsbtc", "coingape", "ambcrypto", "cryptopolitan", "cointelegraph", "dailyhodl", "decrypt",
         "cryptopotato", "bitcoin.com", "bitcoinist", "theblock", "cryptoglobe", "zycrypto", "trustnodes"]
n = pd.read_csv("data/news/coindesk-crypto-news-2020-2025.csv",
                usecols=["published_on", "title", "source"], parse_dates=["published_on"])
n = n.dropna(subset=["title"])
n = n[n["source"].isin(PANEL)]
n = n[(n["published_on"] >= "2021-05-16") & (n["published_on"] < "2024-01-01")]   # sirf exploration; holdout nahi
n["key"] = n["title"].str.lower().str.strip()
n = n.drop_duplicates("key")
sheet = n.sample(100, random_state=42)[["title"]].reset_index(drop=True)
sheet.insert(0, "id", range(1, 101))
sheet["label"] = ""
sheet.to_csv("data/news/label_sheet.csv", index=False, encoding="utf-8-sig")
print("Saved data/news/label_sheet.csv with", len(sheet), "titles")