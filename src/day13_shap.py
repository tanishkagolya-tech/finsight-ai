import sqlite3
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

warnings.filterwarnings("ignore")

# Sirf TRAIN rows. Test set ko haath nahi lagana.
conn = sqlite3.connect("data/finsight.db")
df = pd.read_sql("SELECT * FROM transactions_split WHERE split = 'train'", conn)
conn.close()

y = df["class"].reset_index(drop=True)
X = df.drop(columns=["class", "split", "time"]).reset_index(drop=True)

params = dict(n_estimators=300, max_depth=4, learning_rate=0.1, subsample=0.8,
              colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=42)
model = XGBClassifier(**params).fit(X, y)
explainer = shap.TreeExplainer(model)

rng = np.random.default_rng(42)
fraud_idx = np.where(y == 1)[0]
normal_idx = np.where(y == 0)[0]

# ---------- A) Global importance: gain vs SHAP ----------
nat = rng.choice(len(y), 20000, replace=False)          # asli fraud rate wala sample
sv_nat = explainer(X.iloc[nat])
sv_fraud = explainer(X.iloc[fraud_idx])                  # sirf fraud rows

tab = pd.DataFrame({
    "shap_all_rows": np.abs(sv_nat.values).mean(axis=0),
    "shap_fraud_rows": np.abs(sv_fraud.values).mean(axis=0),
    "gain": model.feature_importances_,
}, index=X.columns)
tab["rank_shap_fraud"] = tab["shap_fraud_rows"].rank(ascending=False).astype(int)
tab["rank_gain"] = tab["gain"].rank(ascending=False).astype(int)
print("A) Top 10 features by mean |SHAP| on fraud rows:")
print(tab.sort_values("shap_fraud_rows", ascending=False).head(10).round(3).to_string())

# ---------- B) Plots (fraud-enriched sample: sabhi frauds + 2000 normal) ----------
Xe = pd.concat([X.iloc[fraud_idx], X.iloc[rng.choice(normal_idx, 2000, replace=False)]])
sv_e = explainer(Xe)

shap.plots.beeswarm(sv_e, max_display=10, show=False)
plt.tight_layout()
plt.savefig("reports/day13_beeswarm.png", dpi=120, bbox_inches="tight")
plt.close()

shap.plots.scatter(sv_e[:, "v17"], color=sv_e[:, "v14"], show=False)
plt.savefig("reports/day13_v17_dependence.png", dpi=120, bbox_inches="tight")
plt.close()

# Sabse mushkil fraud (model ki sabse kam probability, training data par)
pf = model.predict_proba(X.iloc[fraud_idx])[:, 1]
hard = fraud_idx[int(np.argmin(pf))]
print(f"\nB) Frauds with probability < 0.5 (in-sample): {int((pf < 0.5).sum())} of {len(pf)}")
print("   Hardest fraud probability:", round(float(pf.min()), 4))
shap.plots.waterfall(explainer(X.iloc[[hard]])[0], max_display=10, show=False)
plt.savefig("reports/day13_hard_fraud.png", dpi=120, bbox_inches="tight")
plt.close()

# ---------- C) Kya v17, v14, v12 ki jaankari overlap karti hai? ----------
top = list(tab.sort_values("shap_fraud_rows", ascending=False).index[:6])
print("\nC) Correlation between the top features (all train rows):")
print(X[top].corr().round(2).to_string())

# ---------- D) Ablation: feature hata ke 5-fold CV ----------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("\nD) Ablation (PR-AUC, 5-fold CV, same folds as Days 9-12):")
for name, drop in [("all features", []), ("without v17", ["v17"]),
                   ("without v17, v14, v12", ["v17", "v14", "v12"])]:
    s = cross_val_score(XGBClassifier(**params), X.drop(columns=drop), y,
                        cv=skf, scoring="average_precision")
    print(f"   {name:24s} {s.mean():.3f} +/- {s.std():.3f}")
print("\nSaved: reports/day13_beeswarm.png, day13_v17_dependence.png, day13_hard_fraud.png")