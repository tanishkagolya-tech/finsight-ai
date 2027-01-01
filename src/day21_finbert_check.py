import time
import warnings
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

warnings.filterwarnings("ignore")
PANEL = ["newsbtc", "coingape", "ambcrypto", "cryptopolitan", "cointelegraph", "dailyhodl", "decrypt",
         "cryptopotato", "bitcoin.com", "bitcoinist", "theblock", "cryptoglobe", "zycrypto", "trustnodes"]

MODEL = "ProsusAI/finbert"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
LABELS = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
print("Model labels:", LABELS, "| CPU threads:", torch.get_num_threads())


def predict(texts, batch=32, max_len=64):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], padding=True, truncation=True,
                      max_length=max_len, return_tensors="pt")
            out.append(torch.softmax(model(**enc).logits, dim=-1).numpy())
    return np.vstack(out)


# ---- Part 1: 30 headlines. 'expected' is MY judgment, not ground truth ----
tests = [
    ("pos", "Bitcoin surges past $70,000 as ETF inflows hit record"),
    ("neg", "Bitcoin crashes 15% as exchange halts withdrawals"),
    ("neg", "SEC sues Binance over unregistered securities"),
    ("pos", "Whales accumulate Ethereum ahead of upgrade"),
    ("neu", "Bitcoin trades sideways near $60,000"),
    ("neu", "Ethereum price analysis: ETH holds support at $1,800"),
    ("neg", "Bitcoin fails to break $30,000 resistance"),
    ("neg", "Crypto exchange hacked, $200 million stolen"),
    ("pos", "BlackRock files for spot Bitcoin ETF"),
    ("neu", "Bitcoin is not crashing, analysts say"),
    ("neg", "Why is the crypto market down today?"),
    ("neg", "Bitcoin rekt: longs liquidated as price dumps"),
    ("pos", "Bitcoin pumps 10% in an hour"),
    ("neu", "Is this the bottom? Analysts split on Bitcoin outlook"),
    ("pos", "El Salvador adopts Bitcoin as legal tender"),
    ("neg", "China bans crypto mining"),
    ("neg", "Tether reserves audit raises concerns"),
    ("mixed", "Bitcoin dominance rises as altcoins bleed"),
    ("neu", "The Nightly Mint: Daily NFT Recap"),
    ("pos", "Ethereum Merge completed successfully"),
    ("neu", "Binance announces support for network upgrade"),
    ("pos", "Bitcoin hash rate hits all-time high"),
    ("neg", "Bitcoin could drop to $20K, warns analyst"),
    ("pos", "Bitcoin could soar to $100K, says analyst"),
    ("neg", "Fed raises rates, Bitcoin slides"),
    ("neg", "Bitcoin ETF approval delayed again"),
    ("neg", "Crypto lender files for bankruptcy"),
    ("mixed", "Bitcoin is down 5% but long-term holders keep buying"),
    ("neu", "Bitcoin price today"),
    ("neg", "Not bullish on Bitcoin: JPMorgan strategist"),
]
p = predict([t for _, t in tests])
rows, agree, counted = [], 0, 0
print("\nexpected | FinBERT  | score  | headline")
for (exp, title), pr in zip(tests, p):
    lab = LABELS[int(pr.argmax())]
    short = {"positive": "pos", "negative": "neg", "neutral": "neu"}[lab]
    score = pr[LABELS.index("positive")] - pr[LABELS.index("negative")]
    flag = ""
    if exp != "mixed":
        counted += 1
        agree += int(short == exp)
        flag = "" if short == exp else "  <-- differs"
    print(f"{exp:8s} | {lab:8s} | {score:+.2f}  | {title[:62]}{flag}")
print(f"\nAgreement with my own labels (excluding 'mixed'): {agree} of {counted}")

# ---- Part 2: speed and label mix on real titles (exploration period, panel only) ----
n = pd.read_csv("data/news/coindesk-crypto-news-2020-2025.csv",
                usecols=["published_on", "title", "source"], parse_dates=["published_on"])
n = n.dropna(subset=["title"])
n = n[n["source"].isin(PANEL) & (n["published_on"] >= "2021-05-16") & (n["published_on"] < "2024-01-01")]
sample = n["title"].sample(256, random_state=7).tolist()
t0 = time.time()
ps = predict(sample)
sec = time.time() - t0
print(f"\nSpeed: {len(sample) / sec:.1f} titles per second ({sec:.1f} s for {len(sample)})")
print(f"Estimated time for 90,000 titles: {90000 / (len(sample) / sec) / 60:.0f} minutes")
mix = pd.Series([LABELS[i] for i in ps.argmax(axis=1)]).value_counts(normalize=True).round(2)
print("Label mix on 256 random exploration titles:\n", mix.to_string())
sc = ps[:, LABELS.index("positive")] - ps[:, LABELS.index("negative")]
print("Score: mean", round(float(sc.mean()), 3), "| std", round(float(sc.std()), 3))