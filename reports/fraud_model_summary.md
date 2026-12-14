\# Fraud model summary



\*\*Task:\*\* flag fraudulent card transactions (0.167% of rows).

\*\*Data:\*\* 283,726 rows after removing 1,081 duplicates; stratified 80/20 split; test set scored once.

\*\*Model:\*\* XGBoost (300 trees, depth 4, learning rate 0.1), no class weighting.

\*\*Why XGBoost:\*\* CV PR-AUC 0.850 vs 0.750 for logistic regression (better in 5 of 5 folds), same score as Random Forest at one eighth of the time; tuning added only +0.002.

\*\*Threshold:\*\* <value>, chosen from out-of-fold predictions at an assumed cost ratio of 100 (1 missed fraud = 100 false alarms).



\## Test result (95 frauds)

PR-AUC <value> (95% interval <range>). At the threshold: <tp> of 95 frauds caught, <fp> false alarms, precision <value>.



\## What drives it

<top features from SHAP; ablation result>



\## Limits

\- Cost ratio is an assumption.

\- Split is by row; no card ID, so scores may be slightly optimistic.

\- Only 95 test frauds: wide uncertainty.

\- Model leans on v17; shifts in v17 would hurt.

