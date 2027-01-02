# Decision Log

## Day 1

- Python 3.12 chosen over 3.13: ML libraries (SHAP, hmmlearn, torch) support lags behind the newest Python release.
- Virtual environment (.venv): isolates dependencies so the project is reproducible.
- data/ is in .gitignore: raw data is large and can be re-downloaded with yfinance.

## Day 2

- SQLite chosen over PostgreSQL: zero setup, single file, enough for this data size. Can migrate later.
- Lowercased all column names so SQL queries stay consistent.
- Fraud data is ~0.17% positive: accuracy will be a misleading metric. Will use PR-AUC.
- Last row of price data is the current, incomplete day: drop it before modeling.

## Day 3

- Use log returns instead of raw prices: they add up across days and are easier to compare over time.
- Dropped the last (incomplete) day before computing returns.
- BTC returns show fat tails (high excess kurtosis): a normal-distribution risk model would underestimate extreme days.
- BTC volatility clusters: calm and wild periods come in groups. This is why Week 5 forecasts volatility, not price.
- 2021-02-26 BTC volume (351B) is about 3x the next-largest nearby day while price barely moved: likely a data error. Flagged, not deleted. Verify against another source.
- Compare medians as well as means: fraud median ($9.25) is far below normal median ($22.00) even though the fraud mean is higher ($122 vs $88). Amounts are right-skewed, so amount alone cannot detect fraud.
- BTC daily log returns (2020-2026, 2,495 days): mean 0.095%, std 3.14% (about 60% annualized), skew -1.30, excess kurtosis 22.3.
- Worst day 2020-03-12 (log return -0.46, about -37%) is roughly 15 standard deviations below the mean: practically impossible under a normal model.
- Best day 2021-02-08 (log return +0.17, about +19%).

## Day 4

- Fraud data has V1-V28 PCA features (anonymized): interpretable only through importance, not meaning.
- Missing values: 0. Duplicate rows: 1,081 (1,062 normal, 19 fraud). Dropping them before splitting avoids train/test leakage; the fraud class shrinks from 492 to 473 (rate 0.167%).
- Top features by absolute correlation with class: v17 (0.33), v14 (0.30), v12 (0.26). Fraud values sit far below 0 while normal values cluster tightly at 0.
- Fraud amounts cluster at specific values (about $0, $1, $100) while normal amounts are smooth: possible card-testing behaviour (hypothesis, not proven).
- Fraud rate by hour peaks at hours 2 (1.7%) and 4 (1.0%) versus 0.17% overall, but with only 473 frauds the pattern is noisy; 'time' is seconds from the first transaction, not clock time.
- Only 473 frauds after dedup: a 20% test set has about 95 frauds, so metrics are noisy. Use stratified splits and cross-validation in Week 3.

## Day 5

- Week 1 SQL goal reached: 22 queries covering aggregation, window functions (LAG, running MAX, RANK), CTEs, JOINs and HAVING.
- Computed daily returns and drawdown in SQL; will recompute in pandas in Week 2 to cross-check.
- BTC max drawdown in this data: -76.6% (2022-11-21, close 15,787 vs peak 67,567). Top-5 drawdown rows are all from one episode.
- 105 BTC days (about 4%) fell more than 5%. Big crashes are followed by big rebounds (March 2020, Nov 2022, Feb 2026): volatility clustering.
- ETH is more volatile than BTC (best day +25.9% vs +18.8%); 3 of ETH's top-10 days are also BTC top-10 days; ETH rose while BTC fell on 236 days (about 9.5%).
- Big-volume days match big price moves, except 2021-02-26 (volume 351B, price -1.6%): further evidence it is a data error. Its effect on the yearly mean is small (about 0.8B), but it matters for the max and for models.
- BTC average volume is higher in bull years and lowest in 2023 (18.3B).
- Fraud rate is U-shaped by amount (0.256% under 10, 0.061% for 10-50, 0.290% for 200+), peaks at hours 2 and 4, and is 1.48% for zero-amount transactions (8.6x the base rate).
- v14 and v17 averages differ by about 7 units between fraud and normal: strong features for Week 3.

## Day 6

- ADF test: log prices are NOT stationary (BTC p = 0.36; ETH p = 0.055, borderline), log returns ARE stationary (both p < 0.0001). Model returns, not prices.
- Jarque-Bera rejects normality for returns (BTC stat 52,115; ETH 26,326; both p < 0.0001); a simulated normal series passes (stat 0.9, p = 0.64). With 2,500 points the test rejects easily, so normality is judged by excess kurtosis (BTC 22.3, ETH 15.8) and skew (BTC -1.30, ETH -1.00).
- ACF of returns: a few lags cross the 95% band, but the largest is about 0.057 (under 0.4% of variance), so direction is not usefully predictable. The band assumes independent data, so some crossings may be spurious with fat tails.
- ACF of squared returns: positive at all 10 lags for BTC and ETH; ETH is stronger (lags 1, 2, 4, 5, 7 above the band vs 1, 4, 7 for BTC). This is volatility clustering, which is why Week 5 forecasts volatility. Spikes at lags 4 and 7 appear in both coins: unexplained, possibly a weekly effect or driven by a few extreme shared days.

## Day 7

- Correlation measured on returns, not prices (shared trends can inflate price correlation). BTC-ETH return correlation: 0.833 Pearson, 0.816 Spearman (bootstrap 95% interval 0.804 to 0.863); log price correlation was 0.868. BTC explains about 69% of ETH's daily variation.
- Rolling 90-day correlation ranges 0.56 to 0.96 and is highest in windows containing the March 2020 and November 2022 crashes: diversification between BTC and ETH weakens in stress (two episodes, so a pattern, not a proven law).
- ETH is more volatile than BTC: std ratio 1.34 (4.2% vs 3.14%), ETH moved more on 65.3% of days (Wilcoxon p < 0.0001).
- Mann-Whitney U used for fraud vs normal because amounts are skewed. Effect sizes (P fraud > normal): amount 0.444 (weak), v17 0.200 (strong), v14 0.053 (very strong). Features, not amount, carry the signal.
- After dedup, median fraud amount is $9.82 (it was $9.25 with duplicates).
- p-values are tiny with 283k rows, so effect sizes drive decisions.
- Week 2 findings summarized in EDA_findings.md.

## Day 8

- Duplicates removed before splitting (1,081 rows, 19 fraud), leaving 283,726 rows and 473 frauds, so no identical row can appear in both train and test.
- Stratified 80/20 split with random_state=42: train 226,980 rows (378 frauds), test 56,746 rows (95 frauds), both 0.167%. Without stratify, test fraud counts varied by seed (84 to 87 across 5 seeds), so stratify mainly guarantees a fixed test composition.
- Test set is used only once, for the final score. All tuning uses 5-fold stratified CV inside the training set (about 76 validation frauds per fold).
- Split saved in table transactions_split (column 'split') so every later script uses the same rows.
- Time check: 399 frauds in the first 80% of time and 74 in the last 20%, so a time-based split is feasible as a robustness check in Week 3.
- Limitation: the split is by row and the data has no card or customer ID, so related transactions may sit on both sides; scores may be slightly optimistic. Near-duplicates are not removed.
- Scaling and resampling (SMOTE) will be fitted on training folds only, inside a Pipeline.

## Day 9

- Baselines evaluated with 5-fold stratified CV on the training set only (test set untouched). 'time' dropped as a feature: it is only the position inside a 2-day window.
- Dummy model (always predicts the prior): accuracy 0.998, recall 0, PR-AUC 0.002 (about equal to the fraud rate): accuracy is useless here.
- Logistic Regression (threshold 0.5): PR-AUC 0.750 +/- 0.045, precision 0.865, recall 0.627, ROC-AUC 0.976.
- class_weight='balanced': recall 0.902, precision 0.059, PR-AUC 0.750 +/- 0.049. Per fold this catches about 21 more frauds but raises about 1,077 extra false alarms. PR-AUC is unchanged, so it appears to move the operating point rather than improve the ranking (to be verified with threshold tuning on Day 10).
- PR-AUC is the main metric; ROC-AUC (0.976) is flattering on imbalanced data.
- Fold-to-fold std is about 0.05 PR-AUC, so differences smaller than that between models are treated as noise.
- Scaling is inside a Pipeline, so it is fitted on training folds only.

## Day 10

- Threshold analysis uses 5-fold out-of-fold predictions on the training set only (test untouched).
- Pooled OOF PR-AUC: plain 0.751, balanced 0.738 (difference is within the fold-to-fold noise of about 0.05).
- class_weight check: at the same recall (0.902, 341 of 378 frauds), balanced at 0.5 gives 5,492 false alarms (precision 0.058) and the plain model at threshold 0.002 gives 7,220 (precision 0.045). So class_weight is mostly but not purely a threshold shift: it helps somewhat in the high-recall region. The plain threshold was found on a 0.001 grid, so the gap may be slightly exaggerated.
- Cost-based thresholds (ratio = cost of a missed fraud in false-alarm units; 10, 100 and 500 are assumptions): ratio 10 -> threshold 0.046, 307 caught, 125 false alarms, cost 835 (3,780 if nothing is flagged); ratio 100 -> 0.009, 327 caught, 585 false alarms, cost 5,685 (37,800); ratio 500 -> 0.004, 333 caught, 2,525 false alarms, cost 25,025 (189,000). Flagging everything costs 226,602.
- Higher fraud cost lowers the best threshold. The last few frauds are very expensive to catch: even at ratio 500, 45 frauds are missed.
- Thresholds chosen on the same out-of-fold data used to measure cost are optimistic; the final threshold will be applied to the test set once, and re-tuned for every new model.


## Day 11

- Compared LogReg, Random Forest (100 trees) and XGBoost (300 trees, depth 4) with the same 5 stratified folds as Day 9-10, training set only. Hyperparameters are out-of-the-box, not tuned.
- PR-AUC (mean +/- std over folds): LogReg 0.750 +/- 0.045, RandomForest 0.846 +/- 0.031, XGBoost 0.850 +/- 0.027, XGBoost + scale_pos_weight 0.847 +/- 0.027.
- Paired fold-by-fold comparison vs LogReg: XGBoost +0.100 on average and better in 5 of 5 folds (smallest gain +0.061); RandomForest +0.095, 5 of 5. Folds share training rows, so these are not independent tests, but the gain is consistent. XGBoost vs RandomForest differ by 0.004 (XGBoost better in 3 of 5 folds): a tie.
- Fit time per fold: LogReg 0.8 s, RandomForest 61.7 s, XGBoost 7.8 s. XGBoost chosen: same PR-AUC as RandomForest at about one eighth of the time, and about +0.10 PR-AUC over LogReg for about 10x the time.
- scale_pos_weight changed PR-AUC by -0.003 (noise) and distorts probabilities, so plain XGBoost is kept.
- RandomForest has lower ROC-AUC than LogReg (0.959 vs 0.976) but much higher PR-AUC: the two metrics disagree, another reason PR-AUC is the main metric. Possible cause (untested): ROC-AUC is sensitive to frauds ranked very low, PR-AUC to the top of the ranking.
- XGBoost gain importance: v17 0.742, v12 0.082, v14 0.020, amount 0.006. Matches the Day 4/7 findings in the main features, but one feature carries most of the model, which is a risk if v17 shifts. v14 ranks low despite a strong single-feature AUC (0.95), possibly because its information overlaps with v17 (untested; check with SHAP on Day 13). Importance shows what the model used, not why fraud happens.
- Next: tune XGBoost (Day 12), explain it with SHAP (Day 13). Day 10 thresholds do not carry over; re-tune the threshold for the final model.


## Day 12

- Tuned XGBoost with RandomizedSearchCV: 15 random configurations over depth, learning rate, trees, subsample, colsample, min_child_weight and reg_lambda, scored by PR-AUC on the same 5 folds as Days 9-11 (training set only). Search time: 18.2 min.
- Best configuration: max_depth 5, learning_rate 0.03, n_estimators 600, subsample 0.7, colsample_bytree 0.8, min_child_weight 1, reg_lambda 10. Search-fold PR-AUC 0.853 vs default 0.850. This is optimistic because the same folds picked the winner.
- Spread across all 15 configurations: min 0.840, median 0.849, max 0.853 (range 0.013, about half of one fold-to-fold std of 0.028). Tuning barely matters on this data.
- Fresh-fold check (StratifiedKFold seed 7): default 0.852, tuned 0.854, difference +0.002, tuned better in 4 of 5 folds (one fold tied at 3 decimals, one slightly worse). The default itself moved from 0.850 to 0.852 just by changing folds, so a gain of 0.002 is within fold noise.
- Patterns in the top 5: 600 trees in 4 of 5, min_child_weight 1 in 4 of 5, subsample 0.7 in 3 of 5; depth (3-6) and learning rate (0.03-0.1) vary freely. With only 15 configurations these are weak hints, not conclusions.
- Decision: keep the default parameters (300 trees, depth 4, learning rate 0.1): simpler, and the tuned gain is not distinguishable from noise for 18 minutes of search. Tuned parameters are saved in reports/day12_best_params.json.
- Test set still untouched. Next: SHAP explanations (Day 13), then re-tune the threshold for the final model.


## Day 13

- SHAP (TreeExplainer) on the default XGBoost fitted on the training set; explanations use training rows only (test untouched). They describe what the model uses, not why fraud happens.
- Mean |SHAP| on fraud rows: v17 4.98, v14 2.18, v10 1.61, v12 1.31, v4 1.26. On typical (all) rows v14 (1.20) and v4 (1.22) matter more than v17 (0.49): v17 acts mainly when its value is extreme. SHAP and gain disagree beyond the top feature; v14 is SHAP rank 2 but gain rank 3 (gain 0.020).
- Direction (beeswarm on a fraud-enriched sample): low v17 and low v14 push toward fraud, high v4 pushes toward fraud, consistent with Day 4. The sample overstates how often frauds occur.
- Day 11 hypothesis that v14 ranks low because it overlaps with v17: not supported. Top features are uncorrelated (|r| about 0 for v17/v14/v12/v10/v4, expected because v1-v28 are PCA outputs). The low gain for v14 is an artifact of gain importance.
- Ablation (PR-AUC, 5-fold CV): all features 0.850 +/- 0.027, without v17 0.850 +/- 0.030, without v17/v14/v12 0.837 +/- 0.035. Removing v17 costs nothing, so the model does not depend on it, despite its 74% gain share. Removing three features costs about 0.013, within fold noise.
- In-sample, no fraud has probability below 0.5 (hardest 0.60): the model fits its training frauds, so in-sample waterfalls are not informative about real misses.


## Day 14

- Threshold for the XGBoost model chosen from train out-of-fold predictions at cost ratio 100 (assumption): median of the thresholds within 5% of the minimum cost = 0.011.
- Test set scored once with the model fitted on the training set: PR-AUC 0.835 (95% bootstrap interval 0.761 to 0.903), ROC-AUC 0.976. CV was 0.850 +/- 0.027, so the test score is 0.015 lower and inside the CV range. A small drop is expected because models were selected on CV.
- At the threshold: 79 of 95 frauds caught (recall 0.832, interval 0.753 to 0.904), 16 missed, 53 false alarms among 56,651 normal rows (about 0.09%), precision 0.598.
- Cost at ratio 100: 1,653, versus 9,500 if nothing is flagged (about 5.7x lower) and 56,651 if everything is flagged.
- Reference only: LogReg test PR-AUC 0.692 (CV 0.750) vs XGBoost 0.835; the gap is 0.14 on test vs 0.10 in CV, same direction, but one split with 95 frauds. No model or threshold changes were made after seeing test results.
- Intervals reflect test-set sampling only (95 frauds), not training randomness or threshold selection, and treat rows as independent; the split is by row with no card ID.
- Model and threshold saved in models/ for the API in Week 11. Summary in reports/fraud_model_summary.md.


## Day 15

- Error analysis done on training out-of-fold predictions only (the test set was scored once on Day 14 and is not used for any model decision). No model or threshold change was made.
- At threshold 0.011 the OOF analysis has 324 caught and 54 missed frauds out of 378 (recall 0.857). Of the 54 missed, 43 have probability below 0.001 (invisible) and 11 are near misses between 0.001 and the threshold. Lowering the threshold would recover at most the 11 near misses and cost more false alarms.
- Median features of missed frauds are close to normal for v17 (0.66 vs -0.06 normal, -6.45 caught) and v10 (-0.11), only slightly shifted for v14 (-0.90) and v12 (-0.48). Caught frauds have a median amount of 8.42, missed 26.21, normal 22.08. Hypothesis (untested, features are anonymous): there are at least two kinds of fraud, one with extreme feature values that is easy to catch and one that looks like normal traffic. Medians come from only 54 rows.
- Isolation Forest (unsupervised): PR-AUC 0.153 vs XGBoost OOF 0.85; ROC-AUC 0.95 is flattering (same ROC vs PR lesson). Caught frauds sit at median anomaly percentile 0.99 (96% in the top 5%); missed frauds at 0.77 (19% in the top 5%, about 4x the 5% expected for normal rows). Flagging the top 5% would mean about 11,350 alerts for roughly 320 frauds (about 2.8% precision, my estimate).
- Conclusion: most misses look like normal transactions on the available features, so threshold tuning or hyperparameter tuning will not fix them. The ceiling may come from the data (no card, merchant or customer history), not just the model. The fraud model is frozen.


## Day 16

- Volatility forecasting problem: at origin t predict the std of the next 5 daily log returns (r[t+1..t+5]) using data up to t only. Evaluation starts at origin 500, so March 2020 is excluded (reason: one extreme period can dominate the error metrics; the size of that effect was not measured); the last incomplete day is dropped. 1,990 forecast origins from 2021-05-16 to 2026-10-26. Forward windows overlap, so errors are autocorrelated and small differences are weak evidence.
- Baselines: long_run (expanding std), naive_5d (past 5-day std), roll_30d, ewma (lambda 0.94). Metrics: RMSE, MAE, QLIKE (penalizes under-forecasting volatility more).
- BTC (RMSE / MAE / QLIKE): ewma 0.0138 / 0.0105 / 0.572; roll_30d 0.0143 / 0.0108 / 0.649; naive_5d 0.0168 / 0.0123 / 1.585; long_run 0.0182 / 0.0158 / 0.703. MAE vs long_run: ewma -33.7%, roll_30d -31.3%, naive_5d -22.1%.
- ETH has the same ranking: ewma 0.0193 / 0.0145 / 0.603; roll_30d 0.0201 / 0.0150 / 0.683; naive_5d 0.0229 / 0.0166 / 2.398; long_run 0.0248 / 0.0213 / 0.732.
- Rankings agree on RMSE and MAE; naive_5d is worst on QLIKE (worse than long_run) although it beats long_run on RMSE and MAE. Likely cause (untested): the 5-day std can be near zero, and QLIKE punishes under-forecasts heavily.
- EWMA beats roll_30d in all 6 comparisons (3 metrics x 2 coins), but the gap is small (about 3% in MAE, 12% in QLIKE) and no significance test was run.
- Typical error is large: BTC EWMA MAE 0.0105 vs mean target 0.0243 (about 43%); ETH 0.0145 vs 0.0324 (about 45%). The target (std of 5 returns) is noisy, so a perfect model would still have error.
- Chart: forecasts lag spikes (BTC target peaks near 0.098 in Nov 2022 and Feb 2026 while EWMA reaches about 0.053); roll_30d shows plateaus and cliffs when a large day leaves the 30-day window; EWMA decays smoothly.
- Bar for Day 17 and 18: beat EWMA on the same origins (BTC: MAE below 0.0105, RMSE below 0.0138, QLIKE below 0.572).


## Day 17

- Added GARCH(1,1) and GJR-GARCH(1,1) (Student-t errors, constant mean) forecasting the 5-day std, walk-forward: expanding-window refit every 20 days (chosen, not tuned), parameters fixed between refits, variance updated daily from new data; the forecast at origin t uses only data up to t. EWMA is the special case omega = 0, alpha = 0.06, beta = 0.94 with no mean reversion.
- Origins from 2025-11-01 onward (360) are reserved for the final check on Day 19: forecasts saved, not inspected. Day 16 baselines were compared over the full period, so the reserve is only mostly untouched.
- Dev results (1,630 origins, 2021-05-16 to 2025-10-31), BTC (RMSE / MAE / QLIKE): ewma 0.0140 / 0.0108 / 0.5703; roll_30d 0.0146 / 0.0113 / 0.6494; garch 0.0156 / 0.0129 / 0.5604; gjr 0.0155 / 0.0127 / 0.5642. GARCH MAE is 18.7% worse than EWMA, GJR 17.6% worse; GARCH QLIKE is 1.7% better (small, not shown for ETH).
- ETH: ewma 0.0198 / 0.0149 / 0.5728; roll_30d 0.0207 / 0.0155 / 0.6527; garch 0.0210 / 0.0167 / 0.5749; gjr 0.0213 / 0.0169 / 0.5828. EWMA best on all three metrics.
- GARCH has a smaller absolute error than EWMA at only 29% (BTC) and 35% (ETH) of origins. EWMA has the lower MAE in all 5 years for BTC and in 4 of 5 for ETH (GARCH wins only 2021). Windows overlap, so these are not independent trials.
- Last-refit parameters: BTC GARCH alpha 0.073, beta 0.927, persistence 1.000; ETH alpha 0.101, beta 0.899, persistence 1.000; GJR gamma 0.017 (BTC) and 0.039 (ETH): a small extra reaction to negative returns. Persistence near 1 means shocks do not decay, so GARCH behaves almost like EWMA but with noisier estimated parameters (hypothesis, untested).
- Decision: EWMA stays the benchmark; GARCH is not adopted. A fixed-parameter model beat a fitted one on this data. Caveats: 4 models compared, refit interval not tuned, noisy 5-day target, overlapping windows.
- Next: XGBoost on lagged features (Day 18) on the same dev origins; bar to beat for BTC: RMSE 0.0140, MAE 0.0108, QLIKE 0.5703.
- Bias check (dev period, saved forecasts): mean target / EWMA / GARCH = BTC 0.0253 / 0.0280 / 0.0329, ETH 0.0336 / 0.0374 / 0.0426. EWMA over-forecasts by about 11% and GARCH by 27 to 30%; the share of origins with forecast below target is 35 to 37% for EWMA and 24 to 25% for GARCH. This supports the hypothesis that GARCH's higher MAE comes from upward bias, and that its slightly better BTC QLIKE reflects fewer under-forecasts (QLIKE punishes those more), not better forecasts.
- Part of the upward bias common to all models may come from the proxy: the std of 5 returns underestimates volatility (about 6% for normal data) and the target is right-skewed (untested). A constant correction chosen on dev data would be tuning; Day 18 lets the model learn it with walk-forward evaluation instead.

## Day 18

- Added two models on the same walk-forward dev origins (2021-05-16 to 2025-10-31): ewma_adj = EWMA times the median of past target/EWMA ratios (bias correction using only targets already known at each origin) and xgb = XGBoost predicting the ratio target/EWMA from ratio-scaled features. Forecast = EWMA times predicted ratio.
- Leakage control: at each refit origin b the model trains only on origins i <= b - 5, because the target of origin i uses returns up to i + 5. Expanding window, refit every 20 days, fixed hyperparameters (200 trees, depth 3, lr 0.05), not tuned.
- BTC dev (RMSE / MAE / QLIKE): ewma 0.0140 / 0.0108 / 0.5703; ewma_adj 0.0137 / 0.0099 / 0.7366; xgb 0.0141 / 0.0107 / 0.6777. MAE vs ewma: ewma_adj -8.7%, xgb -1.6%.
- ETH dev: ewma 0.0198 / 0.0149 / 0.5728; ewma_adj 0.0191 / 0.0137 / 0.7025; xgb 0.0196 / 0.0144 / 0.6411. MAE vs ewma: ewma_adj -7.9%, xgb -3.0%.
- ewma_adj has lower MAE than ewma in all 5 years for both coins but a smaller absolute error at only 58% (BTC) and 57% (ETH) of origins. xgb has a smaller absolute error than ewma_adj at only 44% (BTC) and 48% (ETH) of origins; ewma_adj has the lower yearly MAE in 5 of 5 BTC years and 4 of 5 ETH years. XGBoost did not learn anything beyond a bias correction.
- Bias (mean forecast / mean target; share of origins with forecast below target): ewma 1.11 (BTC) / 1.11 (ETH), 35% / 37%; ewma_adj 0.91 / 0.94, 50% / 49%; xgb 1.02 / 1.04, 43% / 42%.
- Metric conflict: ewma_adj wins on MAE and RMSE but loses clearly on QLIKE, because it removes EWMA's upward margin and under-forecasts about half the time. For risk use, under-forecasting volatility is the costly error, so QLIKE is the primary metric.
- Feature importance of the last XGBoost refit is flat (about 0.10 to 0.13 each) and differs between BTC and ETH, consistent with weak signal (hypothesis, untested).
- Caveat: ewma_adj uses a median multiplier (the MAE-optimal constant) while xgb is trained with squared error on the ratio, so the objectives differ and favor ewma_adj on MAE. A mean-based multiplier was not tried. ewma_adj was designed after seeing the Day 17 bias check.
- Decision rule fixed BEFORE inspecting the final period (origins from 2025-11-01, 360 per coin): EWMA remains the volatility model unless a challenger (ewma_adj, xgb, garch) beats it on QLIKE for both BTC and ETH in the final period. A challenger that wins only on MAE or RMSE is reported as a less conservative variant, not a replacement. The final period has about 72 independent 5-day windows, so it is noisy.

## Day 19

- Final-period check (origins 2025-11-01 to 2026-10-26, 360 per coin), run once; decision rule fixed on Day 18 before inspection: a challenger (garch, ewma_adj, xgb) replaces EWMA only if its QLIKE beats EWMA for both BTC and ETH. The final period was calmer than dev (mean target BTC 0.0198 vs 0.0253, ETH 0.0272 vs 0.0336).
- BTC final (RMSE / MAE / QLIKE): ewma 0.0127 / 0.0087 / 0.5808; ewma_adj 0.0122 / 0.0078 / 0.7444; xgb 0.0118 / 0.0081 / 0.5986; garch 0.0142 / 0.0109 / 0.5771; gjr (reference) 0.0143 / 0.0110 / 0.5773; roll_30d (reference) 0.0128 / 0.0089 / 0.6455.
- ETH final: ewma 0.0168 / 0.0127 / 0.7405; ewma_adj 0.0160 / 0.0111 / 0.9132; xgb 0.0157 / 0.0118 / 0.6825; garch 0.0189 / 0.0158 / 0.6667; gjr (reference) 0.0191 / 0.0161 / 0.6636; roll_30d (reference) 0.0171 / 0.0129 / 0.8189.
- QLIKE difference vs EWMA (block-bootstrap 95% interval, block 10): garch BTC -0.0037 [-0.157, +0.126], ETH -0.0738 [-0.353, +0.118]; xgb BTC +0.0178 [-0.088, +0.149], ETH -0.0580 [-0.180, +0.029]; ewma_adj BTC +0.164 [-0.008, +0.367], ETH +0.173 [-0.017, +0.424]. The only intervals excluding zero are roll_30d vs EWMA (BTC [+0.004, +0.154], ETH [+0.008, +0.185]): EWMA is better than roll_30d.
- Bias (mean forecast / mean target; share of forecasts below target): ewma 1.12 / 1.15, 33% / 31%; garch 1.36 / 1.37, 20% / 19%; xgb 1.05 / 1.07, 37% / 38%; ewma_adj 0.92 / 0.95, 49% / 43%.
- Rule outcome: garch is the only challenger that beats EWMA on QLIKE for both coins, so under the pre-registered rule GARCH(1,1) is the project's volatility model. The evidence is weak: the BTC QLIKE gain is 0.6%, all garch/xgb/ewma_adj intervals include zero, and GARCH is clearly worse on MAE and RMSE and forecasts about 36% above the target (its QLIKE edge likely reflects over-forecasting, which QLIKE penalizes less; hypothesis, final-period bias is consistent with the dev-period finding). EWMA is kept as the documented simple benchmark.
- Flaw in the rule (my design error): it had no minimum margin and no requirement that the interval exclude zero. A better rule would require a QLIKE improvement of at least a stated percentage with the interval excluding zero; on this data that rule would keep EWMA. The rule was not changed after seeing the result.
- Caveats: about 72 independent 5-day windows in the final period, one calm regime, three challengers tested, part of the period was touched on Day 16 (EWMA vs roll_30d).
- Volatility model for the project: GARCH(1,1) (rule outcome), reported next to EWMA with these caveats. No changes after seeing the final period.


## Day 20

- Week 5 question: does news sentiment add information about the next 5-day volatility beyond EWMA? Data: Hugging Face dataset maryamfakhari/crypto-news-coindesk-2020-2025 (229,172 rows, 79 sources, CryptoCompare feed; license CC BY-NC 4.0: kept under data/, not pushed; learning and portfolio use only). Titles only, because many bodies are boilerplate. The card says the data ends 2025-01-01 but the file has rows to 2025-02-01; January 2025 looks thin (about 147 articles per day vs a 2024 median of 358), so the study window stops at 2024-12-31.
- Split fixed before looking at any sentiment result: exploration origins 2021-05-16 to 2023-12-31; holdout origins 2024-01-01 to 2024-12-26 (about 360), inspected once. The 2024-12-26 end is a conservative cutoff, not a data limit (an earlier note that the target needs news until t+5 was wrong; the target uses prices). The holdout is untouched for the sentiment question only: 2024 price-only EWMA results were seen on Days 16-18.
- Timing rule: articles published up to the end of day t, assuming published_on is UTC. Not verified: the hour-of-day pattern (peak 16-18, trough 4-6) fits UTC and US Eastern equally. Because of this, a one-day lag (news through t-1) will be considered as the primary specification on Day 22.
- Audit (study window 2020-2024): 222,953 articles; per day min 6, median 58, mean 122.0, max 675; 0 days without articles out of 1,827; duplicate titles 0.9%; BTC/ETH titles 67% to 75% in every year; median title 70 characters; timestamps at exactly 00:00:00: 0.1%.
- Main data problem: volume grew 11.7x (10,677 articles in 2020, 124,469 in 2024; median per day 29 to 358) and sources grew from 38 to 62. 2024, the holdout year, holds 56% of the articles. Source mix drifts (coinotag 0% to 14%, cointurken 0% to 6% by 2024). Consequences: raw article counts must not be used; counts will be taken relative to a trailing median; features should be scale-free; a fixed panel of sources present in every year will be examined; titles from cointurken may be non-English (to be checked).
- Known risks: headlines only, reverse causality (news often follows the price move), uneven source quality, different noise level of daily averages in 2024 vs earlier years.
- Decision rule for the holdout will be written on Day 22 before it is inspected, with a minimum QLIKE margin and a confidence interval that must exclude zero (lesson from Day 19).
- Source panel (chosen after the audit but before any volatility or sentiment result): sources with at least 200 articles in every year 2020-2024 give 15 sources and 90,348 articles (40.5% of the study window; 75% of 2020 articles but 31% of 2024). cryptocompare is excluded because its volume is constant (about 262 per year, one post per weekday) while other sources grew 5 to 14x, and its titles looked like a templated "Market Analysis Report" digest (checked only on an early sample). Final panel of 14: newsbtc, coingape, ambcrypto, cryptopolitan, cointelegraph, dailyhodl, decrypt, cryptopotato, bitcoin.com, bitcoinist, theblock, cryptoglobe, zycrypto, trustnodes. The 200-article threshold is arbitrary and the panel keeps only sources that existed since 2020.
- The panel fixes composition drift but not volume drift: panel volume still grew 4.8x (7,998 in 2020 to 38,065 in 2024; coingape 14.6x). Counts will therefore be taken relative to a trailing median. The panel discards 69% of 2024 articles, including coinotag (18,807 articles) and cointurken (10,192).
- Pre-registered: primary analysis uses the 14-source panel; the all-sources version is reported as a robustness check only and does not decide anything.
- Language check: coinotag and cointurken titles contain no non-English letters and the sample titles are English, so FinBERT's English-only limit is not a problem for these sources (heuristic check, plus 6 sampled titles each). Several of their titles read as auto-generated or SEO-style (impression, not measured).


## Day 21

- Installed torch 2.16.0 (CPU) and transformers 5.27.1; loaded ProsusAI/finbert; sentiment score = P(positive) minus P(negative). FinBERT is trained on financial text, not crypto slang, so it is tested rather than trusted.
- Sanity test on 30 hand-written headlines (my own expected labels, deliberately hard cases, so not representative): agreement on 15 of 28 clear cases (54%; 95% interval about 36% to 70%). Patterns: clear price words are handled well; many consequential events get a near-zero score (exchange hack -0.01, Ethereum Merge +0.04); confident errors on neutral titles ("trades sideways near $60,000" -0.76); negation and mixed headlines are missed. Consequence: use the continuous score, not the argmax label.
- Scoring finished: all 88,703 unique panel titles (89,036 panel articles, 2020-2024) scored at about 20 titles per second (about 75 minutes, resumable). Output data/news/finbert_scores.csv (not pushed). File check: 88,703 rows, 88,703 unique ids, 0 missing values, probabilities sum to 1.0.
- First reference sample: 100 random exploration-period panel titles (data/news/label_sheet.csv). I labeled all 100 myself with src/day21_label_human.py, but by my own account I did it hastily and without enough domain knowledge, so those labels are noisy and are NOT used (kept in data/news/label_sheet_human.csv, never compared with FinBERT; the decision was made before any FinBERT comparison). The reference for these 100 titles is the set labeled by Claude (an LLM), headline only. Rules: clearly good news for crypto (approvals, ETF, adoption, whale buying, rally forecasts) = pos; clearly bad news (lawsuits, crackdowns, crash warnings, bankruptcy) = neg; price analysis, explainers, launches, funding rounds, questions, mixed or unclear = neu. Counts pos 35, neg 19, neu 46. Limits: one annotator, an opinion and not ground truth, and the "unsure means neu" rule inflates neutral (always predicting neu scores 46%).
- Second human-label attempt: 40 new random exploration-period panel titles (ids 101-140, not overlapping with the first 100), labeled by me carefully (at least 10 seconds per title, 0 skipped) with src/day21c_label_human2.py. Claude then labeled them independently (pos 12, neg 7, neu 21, counted by hand and matched by the script). Independence caveat: my last two labels (ids 139 and 140, both neu) were visible in the terminal output I pasted before Claude labeled, so Claude saw them; Claude's labels were neu for 139 (same as mine) and neg for 140 (different), so the effect on agreement is at most one title.
- My mix: pos 15, neg 12, neu 13. Agreement: raw 0.68 (27 of 40), Cohen's kappa 0.51 (bootstrap 95% interval 0.30 to 0.72; n = 40, so the interval is wide). Of 13 disagreements, 10 are "I saw a direction, Claude saw neutral" (5 pos, 5 neg), 2 the reverse, and only 1 is an opposite-direction pair (id 137): the disagreement is mostly where neutral begins (I labeled 33% neu vs Claude 53%). Two generic price-analysis titles (ids 103, 138) got opposite labels from me although the rules call for neu, so those two were probably guesses.
- FinBERT on the 27 titles where we agree: accuracy 15/27 = 0.56 vs an always-neu baseline of 0.41 (approximate 95% interval 0.37 to 0.72, which includes the baseline). These are the easy titles, so this is an upper-end estimate; diagnostic only.
- Decisions: the label tests are diagnostics, not gates; they do not change any decision. The decision on news features rests on the holdout QLIKE test (Day 22 onward). For Day 22 FinBERT is compared with Claude's 100 labels (primary), my 40 careful labels and the 27 agreed titles, and all are reported.


## Day 22

- Score file check (repeated): 88,703 rows, 88,703 unique ids, 0 missing, probabilities sum to 1.0; 0 of 89,036 panel articles without a score; 0 of 1,827 days without panel articles.
- FinBERT evaluation (a diagnostic, not a gate), three references, all reported. (A) Claude's labels on 100 titles: argmax accuracy 0.55 (bootstrap 95% 0.45 to 0.65) vs always-neu baseline 0.46, macro-F1 0.52, Spearman(score, label) +0.51 (0.34 to 0.66), pos-vs-neg AUC 0.89 (0.79 to 0.97, 54 titles), mean score by label neg -0.46 / neu 0.07 / pos 0.29. FinBERT says neutral for 20 of 35 pos titles and 9 of 19 neg titles (its label mix: neu 63, pos 20, neg 17 vs Claude's neu 46, pos 35, neg 19). (B) My careful labels on 40 titles: accuracy 0.50 (0.35 to 0.65) vs always-pos baseline 0.38, macro-F1 0.49, Spearman +0.27 (-0.06 to +0.58), AUC 0.68 (0.47 to 0.87, 27 titles), mean score neg -0.28 / neu 0.02 / pos 0.04. (C) The 27 titles where we agree: accuracy 0.56 (0.37 to 0.74) vs always-neu baseline 0.41, macro-F1 0.54, Spearman +0.48 (0.10 to 0.82), AUC 0.82 (0.55 to 1.00, 16 titles), mean score neg -0.59 / neu 0.00 / pos 0.04.
- Reading: (1) the argmax label is not shown to beat the always-neutral baseline on any reference (the baseline lies inside every interval); (2) the continuous score carries signal for separating pos from neg (AUC 0.89 on A with an interval far above 0.5; 0.82 on C; only 0.68 on B with an interval including 0.5); (3) FinBERT under-calls direction (neutral 63% of the time on Claude's 100 titles vs 46% in Claude's labels); (4) hypothesis from small samples: the negative side is scored more clearly than the positive side (mean score of pos titles is about 0.04 on B and C, close to neutral), so neg_share may carry more signal than pos_share. Hence features are built from the continuous score, not from argmax counts. References A and C rest on one LLM annotator or 27 easy titles; B has a wide interval.
- Daily features from the 14-source panel (data/news/daily_features.csv, not pushed): rel_count (articles over the trailing 90-day median, excluding today), mean_score_7d (7-day article-weighted mean of P(pos) - P(neg)), neg_share_7d (share of titles with score below -0.5, 7-day weighted), pos_share (share above 0.5) and score_std (daily). The 0.5 cut-off was fixed now, not tuned. Warm-up: rel_count has 30 missing days, the 7-day features 6 (an earlier comment in the script said 120; that was wrong). Yearly means 2020 / 2021 / 2022 / 2023 / 2024: articles per day 21.1 / 26.1 / 38.5 / 54.5 / 103.3 (4.9x); rel_count 1.054 / 1.057 / 1.139 / 1.139 / 0.962 (volume drift mostly removed; cause of the 2024 dip unknown); mean_score_7d 0.101 / 0.131 / 0.035 / 0.065 / 0.083; neg_share_7d 0.135 / 0.110 / 0.182 / 0.175 / 0.173; pos_share 0.217 / 0.222 / 0.195 / 0.222 / 0.241; score_std 0.476 / 0.455 / 0.506 / 0.519 / 0.526.
- Drift note: neg_share_7d sits at 0.11 to 0.135 in 2020-2021 and 0.17 to 0.18 in 2022-2024, and stays high in 2023-2024 when the market was not falling; the cause (tone change, source mix inside the panel, or a real shift) is untested. mean_score_7d is highest in 2021 and lowest in 2022, which looks consistent with the market cycle (not tested).
- PRE-REGISTRATION for the news test, written before any feature was related to volatility; the holdout is not inspected:
  - Question: do news features add information about the next 5-day volatility beyond price-only features?
  - M0 = the Day 18 XGBoost ratio model, unchanged (same features, hyperparameters, refit every 20 days, training only on origins i <= b - 5, same random seed). M1 = M0 plus five news features taken at day t-1 (primary specification, one-day lag because the time zone is unverified): rel_count, mean_score_7d, neg_share_7d, pos_share, score_std. The same-day version and the all-sources version are secondary. No hyperparameter tuning.
  - The feature list, the 0.5 cut-off and the lag are frozen today. Exploration origins 2021-05-16 to 2023-12-31 are used only to debug code and for a placebo noise-floor check (M1 with the news features shuffled in blocks of 30 days, to measure how much M1 minus M0 moves from XGBoost randomness alone); no feature or model is selected from exploration results. Holdout origins 2024-01-01 to 2024-12-26 (about 360 per coin) are inspected once.
  - Decision rule: M1 is adopted only if, for BOTH BTC and ETH, (QLIKE_M1 - QLIKE_M0) / QLIKE_M0 is at most -3% AND the 95% block-bootstrap (block length 10) interval of the mean per-origin QLIKE difference lies entirely below zero. MAE, RMSE, the same-day and all-sources versions are reported but do not decide.
  - Limits: about 72 independent 5-day windows give low power, so non-adoption does not prove there is no effect; news often follows price moves (reverse causality); labels and FinBERT are noisy; news data ends 2024-12-31, so the Nov 2025+ volatility final period cannot be used; M0 itself did not beat EWMA on Days 18-19, so adoption would only mean incremental information over a model that is not the project's best.


## Day 23

- Code for the pre-registered news test written and run on exploration data only. The script loads no 2024 prices (returns cut at 2023-12-31; last exploration origin 2023-12-26, stricter than the 2023-12-31 written on Day 22) and never reads the holdout. Exploration origins: 2021-05-16 to 2023-12-26, 955 per coin.
- Checks passed for both coins: lag-1 news features equal the previous day's values on sampled dates; no missing news features after warm-up; M0 and M1 train on the same rows. M0 re-run matches the Day 18 saved XGBoost forecasts on all 955 origins (max relative difference 0.00e+00 for BTC and ETH).
- Exploration results are a bug check and a noise-floor estimate only; no feature, cut-off, lag or hyperparameter was changed or selected from them. BTC (RMSE / MAE / QLIKE): ewma 0.0155 / 0.0121 / 0.6454; M0 0.0155 / 0.0119 / 0.7866; M1 lag-1 0.0160 / 0.0125 / 0.7834; M1 same-day 0.0163 / 0.0126 / 0.7947. ETH: ewma 0.0202 / 0.0149 / 0.5679; M0 0.0208 / 0.0151 / 0.6458; M1 lag-1 0.0212 / 0.0154 / 0.6737; M1 same-day 0.0211 / 0.0153 / 0.6675.
- QLIKE change of M1 lag-1 vs M0 in exploration: BTC -0.41% (block-bootstrap 95% interval of the mean difference -0.1087 to +0.0662), ETH +4.33% (-0.0349 to +0.0542); same-day: BTC +1.04%, ETH +3.37%. 3% of M0's QLIKE is 0.0236 (BTC) and 0.0194 (ETH). No sign that news features help; both intervals include zero.
- Placebo noise floor (news features shuffled in 30-day blocks, 6 shuffles, same M1 code): QLIKE change vs M0 ranges from -1.20% to +5.56% on BTC (median +0.20%) and from -2.77% to +4.57% on ETH (median +2.09%). The real M1 results lie inside these ranges on both coins, so real news is not distinguishable from shuffled news, and a 3% margin alone can be met by chance (one ETH shuffle gave -2.77%), which is why the interval condition matters. Six shuffles give only a rough noise floor, and the placebo measures XGBoost randomness and the effect of extra columns, not whether real news carries information. A median placebo change above zero on both coins suggests extra noisy columns slightly hurt (not tested).
- M0 and M1 are both much worse than EWMA in QLIKE (M0: BTC +21.9%, ETH +13.7% vs EWMA; M1 lag-1: +21.4%, +18.6%), so even a 3% win over M0 would not make M1 competitive with the project's best model.
- Low power (rough estimate from the exploration interval widths): half-widths about 0.087 (BTC) and 0.045 (ETH), which is 3.7x and 2.3x the 3% margin; with about 360 holdout origins instead of 955 the intervals should be about 1.6x wider, so the interval can only exclude zero if M1 improves on M0 by roughly 18% (BTC) and 11% (ETH) of its QLIKE. A non-adoption on the holdout would therefore mean "this test cannot detect small effects", not "no effect". The estimate assumes 2024 noise is similar to exploration noise.
- The Day 22 decision rule is unchanged and will be applied once to the 2024 holdout on Day 24. The all-sources secondary version will not be run: it would need about 134,000 more articles scored (about 2 hours) and secondary versions do not decide.


## Day 24

- The 2024 holdout (origins 2024-01-01 to 2024-12-26, 361 per coin) was scored once with the Day 22 rule, unchanged: M1 (M0 plus five news features at day t-1) is adopted only if, for both BTC and ETH, the QLIKE change vs M0 is at most -3% and the 95% block-bootstrap interval (block 10) of the mean per-origin QLIKE difference lies entirely below zero. The script refuses to run twice. No placebo, sub-period breakdown, new specification or all-sources run was added (not pre-registered).
- Code consistency: M0 matches the Day 18 saved XGBoost forecasts on all 361 holdout origins (max relative difference 0.00e+00 for BTC and ETH). The lag-1 check passed on sampled dates.
- BTC holdout (RMSE / MAE / QLIKE): ewma 0.0124 / 0.0098 / 0.4297; M0 0.0122 / 0.0092 / 0.4805; M1 lag-1 0.0121 / 0.0091 / 0.4947; M1 same-day 0.0121 / 0.0090 / 0.4835. ETH: ewma 0.0163 / 0.0123 / 0.4969; M0 0.0152 / 0.0115 / 0.4762; M1 lag-1 0.0154 / 0.0114 / 0.5015; M1 same-day 0.0153 / 0.0114 / 0.4815.
- PRIMARY result, M1 lag-1 vs M0: BTC QLIKE change +2.95% (mean difference +0.0142, 95% interval -0.0160 to +0.0484); ETH +5.31% (+0.0253, -0.0080 to +0.0673). 3% of M0's QLIKE is 0.0144 (BTC) and 0.0143 (ETH). Secondary (not deciding), same-day: BTC +0.63%, ETH +1.11%.
- Rule outcome: BTC FAIL (margin not met, interval not below zero), ETH FAIL (same) -> M1 NOT ADOPTED.
- Reading: no evidence that the news features help. Both point estimates are on the wrong side (M1 slightly worse than M0) and both intervals include zero, so it cannot be said that M1 is really worse. Exploration pointed the same way (BTC -0.41%, ETH +4.33%). The intervals' lower bounds imply that any benefit of the news features is at most about 3.3% (BTC) and 1.7% (ETH) of M0's QLIKE (95% bootstrap, one year, treating days as exchangeable within blocks). An improvement of about 7% (BTC) or 9% (ETH) would have been needed to exclude zero. This is not proof that news carries no information: effects of 1 to 3% cannot be ruled out or detected with this test. MAE and RMSE differences between M1 and M0 are about 1% or less and mixed in sign; they were not part of the rule.
- Correction to Day 23: my power estimate there was wrong. I expected holdout intervals about 1.6x wider than in exploration (half-widths about 0.14 for BTC and 0.07 for ETH) and a needed improvement of about 18% (BTC) and 11% (ETH). The actual half-widths were about 0.032 (BTC) and 0.038 (ETH), so the test was more sensitive than I said. Likely reason (untested): 2024 was calmer than the exploration years, which included the 2022 shocks.
- The ETH +5.31% is above the exploration placebo maximum (+4.57%) but the placebo used only 6 shuffles and the interval includes zero; it is not treated as a finding and no further checks are run.
- Side note (not used for any decision): in 2024 M0 beat EWMA on ETH in RMSE, MAE and QLIKE, but on BTC M0 had a worse QLIKE than EWMA (0.4805 vs 0.4297). This period belongs to the Day 18 dev period; the project's volatility model stays GARCH(1,1) from the Day 19 rule, reported next to EWMA.
- News sentiment work is closed here. News features are not used in the deployed pipeline.
- Lessons: (1) Day 19's rule had no margin and Day 22 fixed that, with the margin and interval both required; (2) labels and FinBERT were noisy, so features were built from the continuous score; (3) my power estimate was off by a large factor, so estimates made before a test are to be stated as rough and checked afterwards; (4) the pre-registered process gave a clean answer without any post-hoc digging.


## Day 25

- Deployment plan: a Streamlit app on Streamlit Community Cloud (free, deployed from the public GitHub repo). Reason: Hugging Face Spaces docs say Docker and Gradio Spaces need a paid plan; only static Spaces are free. Community Cloud hosts only Streamlit apps, and its free memory is small (a community post says about 1 GB; I did not confirm this on an official page), so the deployed app will not import torch or transformers. The FastAPI service is built and tested in the repo but not hosted there. Docker Desktop is not installed (several GB); a Dockerfile will only be called tested if it is actually built.
- Serving code separated from experiment scripts: package fincore (fincore/fraud.py) loads models/xgb_fraud.joblib and models/threshold.json (threshold 0.011, chosen on Day 14 at an assumed cost ratio of 100) and scores transactions; it validates columns and missing values, ignores extra columns, and returns probability and alert.
- Demo sample app_data/sample_transactions.csv: 200 rows from the test split (40 fraud, 160 normal, seed 42), which the model never trained on. It is fraud-enriched (20% vs 0.167% in reality), so demo precision is not representative: on this sample the model catches 32 of 40 frauds with 0 of 160 false alarms (precision 100%), while on the full test set it caught 79 of 95 with 53 false alarms (precision 0.60). The zero false alarms is also expected by chance (about 0.15 expected). The app must show the real numbers next to the demo. Dataset attribution (ULB credit-card fraud dataset, license as listed on its Kaggle page; to be confirmed) goes in the README.
- Tests (pytest, 5 passed in 4.84 s): probabilities in [0, 1], alert equals probability at or above the threshold, frauds score higher than normals on average, missing column raises an error, extra columns are ignored.
- Incident: pytest's default file pattern (*_test.py) collected src/day14_final_test.py. Its run-once guard exited at import, so the test set was NOT re-scored (reports/day14_test_results.json still has its Day 14 timestamp, 14-12-2026 09:50; checked). Without that guard the import would have re-run the final test. Fix: pytest.ini with testpaths = tests and python_files = test_*.py. Lesson: name scripts that must run only once so tools cannot import them by accident, and keep tool configuration explicit.
- Requirements: the full environment freeze is now requirements-dev.txt; the root requirements.txt will be replaced by a lean app-only file on Day 29 (it must not contain torch).


## Day 26

- Price data for the app: yfinance's own README says the Yahoo Finance API is intended for personal use and points to Yahoo's terms for data rights. I did not read those terms in full. Decision: raw prices are never committed (data/ is gitignored and nothing was pushed); the app fetches live at runtime; if the fetch fails it falls back to app_data/last_forecast.json, which holds only derived forecast numbers and a date (treating derived numbers as different from redistributing the dataset is my judgment, not a legal conclusion). Tests use synthetic data, so they do not depend on the network.
- fincore/vol.py: EWMA (lambda 0.94) and GARCH(1,1) with Student-t errors and constant mean, fitted on all available daily log returns (at least 500 required), forecasting the typical size of daily returns over the next 5 days (square root of the mean of the 5 variance forecasts), annualized with sqrt(365). It validates dates, duplicates and prices. fincore/data.py loads live closes through yfinance and drops today's incomplete row. The app will show GARCH (the Day 19 rule outcome) next to EWMA, with a note that GARCH over-forecast the target by about 36% on average in the 2025-26 final period.
- Tests: 7 new pytest tests on synthetic GARCH data (log returns, EWMA of constant-size returns, structure and ranges, reaction to a shock, too-short series, non-positive prices, unsorted input). Result: 12 passed in 18.92 s (5 earlier + 7 new).
- Consistency check against the Day 17 saved forecasts (origins 500, 700, 1000, 1400, 1800 for GARCH; 500, 1000, 1500, 2000, 2400 for EWMA): EWMA max absolute difference 0.00e+00 for both coins. GARCH max relative difference 1.94% (BTC) and 3.90% (ETH); at 5 of 10 origins the difference is about zero and at the other 5 the serving forecast is higher (1.25% to 3.90%). Likely cause (untested): when persistence is near 1, the Day 17 code used the sample variance as unconditional variance (a flat variance path), while arch's forecast keeps adding omega at each step. The 5% tolerance was my own choice. Consequence: the served GARCH is slightly more conservative than the Day 17 version that the Day 19 rule evaluated, so the Day 19 bias finding (about 36% above target) applies to the Day 17 version and may be slightly larger for the served one.
- Fallback file written 2027-01-02 16:37 UTC, as of 2027-01-01 (2,557 returns): BTC 5-day daily vol EWMA 3.55% (annualized 67.8%), GARCH 3.79% (72.4%); ETH EWMA 3.22% (61.5%), GARCH 3.56% (68.1%). GARCH persistence is 1.0 (fit at the boundary) for both coins, converged. These are volatility forecasts, not price forecasts.

