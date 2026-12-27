import json
import sqlite3
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# Sirf TRAIN rows. Test set ko haath nahi lagana.
conn = sqlite3.connect("data/finsight.db")
df = pd.read_sql("SELECT * FROM transactions_split WHERE split = 'train'", conn)
conn.close()

y = df["class"].reset_index(drop=True)
X = df.drop(columns=["class", "split", "time"]).reset_index(drop=True)
thr = json.load(open("models/threshold.json"))["threshold"]
params = dict(n_estimators=300, max_depth=4, learning_rate=0.1, subsample=0.8,
              colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=42)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof = cross_val_predict(XGBClassifier(**params), X, y, cv=skf, method="predict_proba")[:, 1]
pos = (y == 1).values
caught = pos & (oof >= thr)
missed = pos & (oof < thr)

print(f"Threshold {thr:.3f} | frauds {pos.sum()} | caught {caught.sum()} | missed {missed.sum()}")
print("XGBoost OOF PR-AUC:", round(average_precision_score(y, oof), 3))

# ---------- A) Missed frauds kitne door hain? ----------
pm = oof[missed]
print("\nA) OOF probability of the missed frauds:")
print("   percentiles 10/50/90:", np.round(np.percentile(pm, [10, 50, 90]), 4))
print("   below 0.001 (invisible):", int((pm < 0.001).sum()),
      "| between 0.001 and threshold (near miss):", int(((pm >= 0.001) & (pm < thr)).sum()))

# ---------- B) Missed frauds ke features ----------
cols = ["v17", "v14", "v12", "v10", "v4", "amount"]
tab = pd.DataFrame({
    "normal": X.loc[~pos, cols].median(),
    "caught fraud": X.loc[caught, cols].median(),
    "missed fraud": X.loc[missed, cols].median(),
}).round(2)
print("\nB) Median feature values:")
print(tab.to_string())

# ---------- C) Isolation Forest (labels use nahi hote) ----------
iso = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1).fit(X)
score = -iso.score_samples(X)  # zyada = zyada anomalous
print("\nC) Isolation Forest vs XGBoost (train rows):")
print("   IsolationForest PR-AUC:", round(average_precision_score(y, score), 3),
      "| ROC-AUC:", round(roc_auc_score(y, score), 3))
pct = pd.Series(score).rank(pct=True).values
print("   median anomaly percentile -> normal:", round(float(np.median(pct[~pos])), 2),
      "| caught fraud:", round(float(np.median(pct[caught])), 2),
      "| missed fraud:", round(float(np.median(pct[missed])), 2))
print("   share in the top 5% most anomalous -> caught:", round(float((pct[caught] >= 0.95).mean()), 2),
      "| missed:", round(float((pct[missed] >= 0.95).mean()), 2))