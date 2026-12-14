import json
import os
import sys
import sqlite3
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix, recall_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

RESULT = "reports/day14_test_results.json"
if os.path.exists(RESULT) and "--force" not in sys.argv:
    print("The test set was already scored once. See", RESULT, "- not running again.")
    sys.exit()

conn = sqlite3.connect("data/finsight.db")
tr = pd.read_sql("SELECT * FROM transactions_split WHERE split = 'train'", conn)
te = pd.read_sql("SELECT * FROM transactions_split WHERE split = 'test'", conn)
conn.close()


def prep(d):
    y = d["class"].reset_index(drop=True)
    X = d.drop(columns=["class", "split", "time"]).reset_index(drop=True)
    return X, y


Xtr, ytr = prep(tr)
Xte, yte = prep(te)
params = dict(n_estimators=300, max_depth=4, learning_rate=0.1, subsample=0.8,
              colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=42)
RATIO = 100  # ASSUMPTION: 1 missed fraud = 100 false alarms

# ---------- Step A: threshold, sirf TRAIN ke out-of-fold predictions se ----------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = cross_val_predict(XGBClassifier(**params), Xtr, ytr, cv=skf, method="predict_proba")[:, 1]
pos = ytr.values == 1
ts = np.linspace(0.001, 0.999, 999)
cost = np.array([RATIO * int((~(oof >= t) & pos).sum()) + int(((oof >= t) & ~pos).sum()) for t in ts])
good = ts[cost <= cost.min() * 1.05]
thr = float(np.median(good))
print(f"OOF cost minimum {cost.min()} at threshold {ts[cost.argmin()]:.3f}")
print(f"Thresholds within 5% of the minimum: {good.min():.3f} to {good.max():.3f} -> chosen threshold {thr:.3f}")

# ---------- Step B: final model train par, TEST par ek baar ----------
final = XGBClassifier(**params).fit(Xtr, ytr)
p = final.predict_proba(Xte)[:, 1]
pred = p >= thr
tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
n_f, n_n = int(yte.sum()), int((yte == 0).sum())

pr_auc = average_precision_score(yte, p)
roc = roc_auc_score(yte, p)
prec = tp / max(tp + fp, 1)
rec = tp / n_f
test_cost = RATIO * fn + fp

# Bootstrap: 95 fraud ke saath score kitna hil sakta hai
rng = np.random.default_rng(42)
yv = yte.values
boot_ap, boot_rec = [], []
for _ in range(1000):
    i = rng.integers(0, len(yv), len(yv))
    if yv[i].sum() == 0:
        continue
    boot_ap.append(average_precision_score(yv[i], p[i]))
    boot_rec.append(recall_score(yv[i], pred[i]))
ap_lo, ap_hi = np.percentile(boot_ap, [2.5, 97.5])
rc_lo, rc_hi = np.percentile(boot_rec, [2.5, 97.5])

# Reference only (selection nahi): LogReg
lr = Pipeline([("s", StandardScaler()), ("lr", LogisticRegression(max_iter=1000))]).fit(Xtr, ytr)
lr_ap = average_precision_score(yte, lr.predict_proba(Xte)[:, 1])

print(f"\nTEST SET ({len(yte)} rows, {n_f} frauds)")
print(f"PR-AUC {pr_auc:.3f}  (95% bootstrap interval {ap_lo:.3f} to {ap_hi:.3f})   [CV was 0.850 +/- 0.027]")
print(f"ROC-AUC {roc:.3f}")
print(f"At threshold {thr:.3f}: frauds caught {tp} of {n_f} (recall {rec:.3f}, interval {rc_lo:.2f} to {rc_hi:.2f}), "
      f"false alarms {fp}, precision {prec:.3f}")
print(f"Confusion matrix: TN {tn}  FP {fp}  FN {fn}  TP {tp}")
print(f"Cost at ratio {RATIO}: model {test_cost} | flag nothing {RATIO * n_f} | flag everything {n_n}")
print(f"Reference only (not used for selection): LogReg test PR-AUC {lr_ap:.3f}")

joblib.dump(final, "models/xgb_fraud.joblib")
json.dump({"threshold": thr, "ratio": RATIO}, open("models/threshold.json", "w"))
json.dump({"threshold": thr, "ratio": RATIO, "pr_auc": float(pr_auc), "roc_auc": float(roc),
           "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
           "ap_ci": [float(ap_lo), float(ap_hi)], "recall_ci": [float(rc_lo), float(rc_hi)],
           "logreg_ap": float(lr_ap)}, open(RESULT, "w"), indent=2)
print("\nSaved models/xgb_fraud.joblib, models/threshold.json and", RESULT)
