import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, accuracy_score

warnings.filterwarnings("ignore")

code = ("ppupuuuuuu" "upnnupnuuu" "uuunppppun" "uuunpppuun")   # ids 101-140
m = {"p": "pos", "n": "neg", "u": "neu"}


def read(p):
    try:
        return pd.read_csv(p, encoding="utf-8-sig", keep_default_na=False)
    except UnicodeDecodeError:
        return pd.read_csv(p, encoding="cp1252", keep_default_na=False)


h = read("data/news/label_sheet2_human.csv")
h["id"] = h["id"].astype(int)
assert len(code) == 40, "code length"
assert h["title"].iloc[0].startswith("Ethereum Whale With $800 Million"), "sheet order differs"
assert h["title"].iloc[-1].find("Kevin O") > 0, "sheet order differs"
d = h.sort_values("id").reset_index(drop=True).copy()
d["label_claude"] = [m[c] for c in code]
d = d[d["label_human"].isin(["pos", "neg", "neu"])].copy()
d.to_csv("data/news/label_sheet2_both.csv", index=False, encoding="utf-8-sig")

a, b = d["label_human"].values, d["label_claude"].values
print("Titles compared:", len(d))
print("Your label mix:  ", d["label_human"].value_counts().to_dict())
print("Claude label mix:", d["label_claude"].value_counts().to_dict())
rng = np.random.default_rng(42)
ks = [cohen_kappa_score(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(2000))]
lo, hi = np.nanpercentile(ks, [2.5, 97.5])
print(f"\nRaw agreement {np.mean(a == b):.2f} | Cohen's kappa {cohen_kappa_score(a, b):.2f} "
      f"(95% interval {lo:.2f} to {hi:.2f})")
print("\nAgreement table (rows = you, columns = Claude):")
print(pd.crosstab(d["label_human"], d["label_claude"]).to_string())
dis = d[d["label_human"] != d["label_claude"]]
print(f"\nDisagreements ({len(dis)}):")
for _, r in dis.iterrows():
    print(f"  {r['id']} | you {r['label_human']} | Claude {r['label_claude']} | {r['title'][:75]}")

# FinBERT on titles where we agree (tiny sample, extra diagnostic only)
uniq = pd.read_csv("data/news/unique_titles.csv", keep_default_na=False)
sc = pd.read_csv("data/news/finbert_scores.csv").drop_duplicates("tid")
uniq = uniq.merge(sc, on="tid", how="left")
uniq["tkey"] = uniq["title"].str.strip()
g = d[d["label_human"] == d["label_claude"]].copy()
g["tkey"] = g["title"].astype(str).str.strip()
g = g.merge(uniq[["tkey", "p_pos", "p_neg", "p_neu"]].drop_duplicates("tkey"), on="tkey", how="left").dropna(subset=["p_pos"])
g["finbert"] = np.array(["pos", "neg", "neu"])[g[["p_pos", "p_neg", "p_neu"]].values.argmax(axis=1)]
base = g["label_human"].value_counts(normalize=True)
print(f"\nFinBERT on the {len(g)} titles where we agree: accuracy {accuracy_score(g['label_human'], g['finbert']):.2f} "
      f"| always-'{base.index[0]}' baseline {base.iloc[0]:.2f}  (tiny sample, diagnostic only)")