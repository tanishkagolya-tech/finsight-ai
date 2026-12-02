import json
import sqlite3
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, cross_val_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# Sirf TRAIN rows. Test set ko haath nahi lagana.
conn = sqlite3.connect("data/finsight.db")
df = pd.read_sql("SELECT * FROM transactions_split WHERE split = 'train'", conn)
conn.close()

y = df["class"]
X = df.drop(columns=["class", "split", "time"])

base = dict(tree_method="hist", n_jobs=-1, random_state=42)
default = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                        subsample=0.8, colsample_bytree=0.8, **base)

space = {
    "n_estimators": [200, 400, 600],
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.03, 0.05, 0.1, 0.2],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "min_child_weight": [1, 3, 5],
    "reg_lambda": [1, 5, 10],
}

N_ITER = 15  # time zyada lage to 8 kar do
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)   # Day 9-11 wale folds

t0 = time.time()
search = RandomizedSearchCV(XGBClassifier(**base), space, n_iter=N_ITER,
                            scoring="average_precision", cv=skf, random_state=42,
                            n_jobs=1, refit=False, verbose=1)
search.fit(X, y)
print(f"\nSearch time: {(time.time() - t0) / 60:.1f} min")

res = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
cols = ["mean_test_score", "std_test_score", "param_max_depth", "param_learning_rate",
        "param_n_estimators", "param_subsample", "param_colsample_bytree",
        "param_min_child_weight", "param_reg_lambda"]
print("\nTop 5 of", N_ITER, "configurations (search folds):")
print(res[cols].head(5).round(3).to_string(index=False))
print("\nAll", N_ITER, "scores: min", round(res["mean_test_score"].min(), 3),
      "| median", round(res["mean_test_score"].median(), 3),
      "| max", round(res["mean_test_score"].max(), 3))

best = search.best_params_
print("\nBest params:", best)
json.dump({k: (v.item() if hasattr(v, "item") else v) for k, v in best.items()},
          open("reports/day12_best_params.json", "w"), indent=2)

tuned = XGBClassifier(**best, **base)

# Alag fold split (seed 7) par dono ko dobara check karo: kam optimistic
skf2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
s_def = cross_val_score(default, X, y, cv=skf2, scoring="average_precision")
s_tun = cross_val_score(tuned, X, y, cv=skf2, scoring="average_precision")
print("\nFresh folds (seed 7), PR-AUC:")
print("  default:", np.round(s_def, 3), "| mean", round(s_def.mean(), 3))
print("  tuned:  ", np.round(s_tun, 3), "| mean", round(s_tun.mean(), 3))
d = s_tun - s_def
print(f"  tuned - default: mean {d.mean():+.3f} | better in {int((d > 0).sum())} of 5 folds")