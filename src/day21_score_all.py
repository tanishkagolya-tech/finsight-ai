import os
import time
import warnings
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

warnings.filterwarnings("ignore")
PANEL = ["newsbtc", "coingape", "ambcrypto", "cryptopolitan", "cointelegraph", "dailyhodl", "decrypt",
         "cryptopotato", "bitcoin.com", "bitcoinist", "theblock", "cryptoglobe", "zycrypto", "trustnodes"]
SRC = "data/news/coindesk-crypto-news-2020-2025.csv"
ART = "data/news/panel_articles.csv"
UNIQ = "data/news/unique_titles.csv"
OUT = "data/news/finbert_scores.csv"
CHUNK, BATCH = 2048, 64

if not os.path.exists(UNIQ):
    n = pd.read_csv(SRC, usecols=["published_on", "title", "source"], parse_dates=["published_on"])
    n = n.dropna(subset=["title"])
    n["title"] = n["title"].str.strip()
    n = n[(n["title"] != "") & n["source"].isin(PANEL)
          & (n["published_on"] >= "2020-01-01") & (n["published_on"] < "2025-01-01")].reset_index(drop=True)
    u = pd.DataFrame({"title": n["title"].unique()})
    u["len"] = u["title"].str.len()
    u = u.sort_values(["len", "title"], ascending=[False, True]).reset_index(drop=True)
    u["tid"] = u.index
    n = n.merge(u[["title", "tid"]], on="title", how="left")
    n[["published_on", "source", "tid"]].to_csv(ART, index=False)
    u[["tid", "title"]].to_csv(UNIQ, index=False, encoding="utf-8")
    print(f"Panel articles: {len(n)} | unique titles to score: {len(u)}")

u = pd.read_csv(UNIQ, keep_default_na=False)
if os.path.exists(OUT):
    done = pd.read_csv(OUT).dropna().drop_duplicates("tid")
    done["tid"] = done["tid"].astype(int)
    done.to_csv(OUT, index=False)
    done_ids = set(done["tid"])
else:
    pd.DataFrame(columns=["tid", "p_pos", "p_neg", "p_neu"]).to_csv(OUT, index=False)
    done_ids = set()
todo = u[~u["tid"].isin(done_ids)]
print(f"Already scored: {len(done_ids)} | to do: {len(todo)}", flush=True)

tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").eval()
cols = [model.config.id2label[i].lower() for i in range(3)]

t0, scored = time.time(), 0
for s in range(0, len(todo), CHUNK):
    ch = todo.iloc[s:s + CHUNK]
    texts = ch["title"].tolist()
    probs = []
    with torch.inference_mode():
        for i in range(0, len(texts), BATCH):
            enc = tok(texts[i:i + BATCH], padding=True, truncation=True, max_length=64, return_tensors="pt")
            probs.append(torch.softmax(model(**enc).logits, dim=-1).numpy())
    P = np.vstack(probs)
    res = pd.DataFrame({"tid": ch["tid"].values,
                        "p_pos": P[:, cols.index("positive")],
                        "p_neg": P[:, cols.index("negative")],
                        "p_neu": P[:, cols.index("neutral")]})
    res.to_csv(OUT, mode="a", header=False, index=False)
    scored += len(ch)
    rate = scored / (time.time() - t0)
    print(f"{len(done_ids) + scored}/{len(u)} scored | {rate:.1f} titles/s | "
          f"about {(len(todo) - scored) / rate / 60:.0f} min left", flush=True)
print("Finished.")