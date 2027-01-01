import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, cohen_kappa_score

warnings.filterwarnings("ignore")
LAB = ["neg", "neu", "pos"]


def read(path):
    try:
        return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp1252", keep_default_na=False)


hum = read("data/news/label_sheet_human.csv")
cla = read("data/news/label_sheet_claude.csv")
d = cla[["id", "title", "label_claude"]].merge(hum[["id", "label_human"]], on="id", how="left")
d["label_human"] = d["label_human"].replace("", np.nan)
d["tkey"] = d["title"].astype(str).str.strip()

uniq = pd.read_csv("data/news/unique_titles.csv", keep_default_na=False)
sc = pd.read_csv("data/news/finbert_scores.csv").drop_duplicates("tid")
uniq = uniq.merge(sc, on="tid", how="left")
uniq["tkey"] = uniq["title"].str.strip()
d = d.merge(uniq[["tkey", "p_pos", "p_neg", "p_neu"]].drop_duplicates("tkey"), on="tkey", how="left")
print("Titles without a FinBERT score:", int(d["p_pos"].isna().sum()), "of", len(d))
d = d.dropna(subset=["p_pos"]).copy()
d["score"] = d["p_pos"] - d["p_neg"]
d["finbert"] = np.array(["pos", "neg", "neu"])[d[["p_pos", "p_neg", "p_neu"]].values.argmax(axis=1)]
print("FinBERT label mix on these titles:", d["finbert"].value_counts().to_dict())


def evaluate(df, ref, name, B=2000):
    y, p, n = df[ref].values, df["finbert"].values, len(df)
    rng = np.random.default_rng(42)
    boots = [accuracy_score(y[i], p[i]) for i in (rng.integers(0, n, n) for _ in range(B))]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    base = pd.Series(y).value_counts(normalize=True)
    rho = spearmanr(df["score"], df[ref].map({"neg": -1, "neu": 0, "pos": 1}))[0]
    print(f"\n=== FinBERT vs {name} (n = {n}) ===")
    print(f"accuracy {accuracy_score(y, p):.2f} (95% interval {lo:.2f} to {hi:.2f}) | "
          f"always-'{base.index[0]}' baseline {base.iloc[0]:.2f} | macro-F1 {f1_score(y, p, average='macro', labels=LAB):.2f} | "
          f"Spearman(score, label) {rho:+.2f}")
    print("mean FinBERT score by reference label:", df.groupby(ref)["score"].mean().round(2).to_dict())
    cm = pd.DataFrame(confusion_matrix(y, p, labels=LAB),
                      index=[f"ref {l}" for l in LAB], columns=[f"finbert {l}" for l in LAB])
    print(cm.to_string())


h = d.dropna(subset=["label_human"]).copy()
print("\nHuman-labeled titles:", len(h))
if len(h) >= 20:
    evaluate(h, "label_human", "my labels")
    evaluate(h, "label_claude", "Claude labels (same titles)")
    print(f"\nAgreement between me and Claude on these titles: {(h['label_human'] == h['label_claude']).mean():.2f} | "
          f"Cohen's kappa {cohen_kappa_score(h['label_human'], h['label_claude']):.2f}")
    both = h[h["label_human"] == h["label_claude"]]
    evaluate(both, "label_human", "labels where we both agree")
evaluate(d, "label_claude", "Claude labels (all 100)")