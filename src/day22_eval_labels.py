import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score

warnings.filterwarnings("ignore")
LAB = ["neg", "neu", "pos"]
ORD = {"neg": -1, "neu": 0, "pos": 1}


def read(path):
    try:
        return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp1252", keep_default_na=False)


uniq = read("data/news/unique_titles.csv")
sc = pd.read_csv("data/news/finbert_scores.csv").drop_duplicates("tid")
uniq = uniq.merge(sc, on="tid", how="left")
uniq["tkey"] = uniq["title"].astype(str).str.strip()
fb = uniq[["tkey", "p_pos", "p_neg", "p_neu"]].drop_duplicates("tkey")


def attach(df):
    df = df.copy()
    df["tkey"] = df["title"].astype(str).str.strip()
    df = df.merge(fb, on="tkey", how="left")
    miss = int(df["p_pos"].isna().sum())
    if miss:
        print(f"  warning: {miss} titles without a FinBERT score (dropped)")
    df = df.dropna(subset=["p_pos"]).copy()
    df["score"] = df["p_pos"] - df["p_neg"]
    df["finbert"] = np.array(["pos", "neg", "neu"])[df[["p_pos", "p_neg", "p_neu"]].values.argmax(axis=1)]
    return df


def evaluate(df, ref, name, B=2000):
    y, p, n = df[ref].values, df["finbert"].values, len(df)
    rng = np.random.default_rng(42)
    idx = [rng.integers(0, n, n) for _ in range(B)]
    acc = accuracy_score(y, p)
    lo, hi = np.percentile([accuracy_score(y[i], p[i]) for i in idx], [2.5, 97.5])
    base = pd.Series(y).value_counts(normalize=True)
    f1 = f1_score(y, p, average="macro", labels=LAB)
    s, o = df["score"].values, df[ref].map(ORD).values
    rho = spearmanr(s, o)[0]
    rlo, rhi = np.nanpercentile([spearmanr(s[i], o[i])[0] for i in idx], [2.5, 97.5])
    print(f"\n=== FinBERT vs {name} (n = {n}) ===")
    print(f"argmax accuracy {acc:.2f} (95% {lo:.2f} to {hi:.2f}) | always-'{base.index[0]}' baseline "
          f"{base.iloc[0]:.2f} | macro-F1 {f1:.2f}")
    pn = df[df[ref].isin(["pos", "neg"])]
    if pn[ref].nunique() == 2 and len(pn) >= 10:
        yb, sb = (pn[ref] == "pos").astype(int).values, pn["score"].values
        auc = roc_auc_score(yb, sb)
        aucs = []
        for _ in range(B):
            i = rng.integers(0, len(yb), len(yb))
            if yb[i].min() != yb[i].max():
                aucs.append(roc_auc_score(yb[i], sb[i]))
        alo, ahi = np.percentile(aucs, [2.5, 97.5])
        print(f"Spearman(score, label) {rho:+.2f} (95% {rlo:+.2f} to {rhi:+.2f}) | "
              f"pos-vs-neg AUC {auc:.2f} (95% {alo:.2f} to {ahi:.2f}) on {len(pn)} titles")
    else:
        print(f"Spearman(score, label) {rho:+.2f} (95% {rlo:+.2f} to {rhi:+.2f}) | AUC: too few pos/neg titles")
    print("mean FinBERT score by reference label:", df.groupby(ref)["score"].mean().round(2).to_dict())
    cm = pd.DataFrame(confusion_matrix(y, p, labels=LAB),
                      index=[f"ref {l}" for l in LAB], columns=[f"finbert {l}" for l in LAB])
    print(cm.to_string())


A = attach(read("data/news/label_sheet_claude.csv"))
print("FinBERT label mix on Claude's 100 titles:", A["finbert"].value_counts().to_dict())
evaluate(A, "label_claude", "A: Claude labels")

B = attach(read("data/news/label_sheet2_both.csv"))
B = B[B["label_human"].isin(["pos", "neg", "neu"])]
evaluate(B, "label_human", "B: my careful labels")
C = B[B["label_human"] == B["label_claude"]]
evaluate(C, "label_human", "C: titles where we agree")