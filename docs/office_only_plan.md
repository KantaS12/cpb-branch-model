# The office model on its own: plan (written 2026-11-26 16:02 HST, before any run)

Copied from the CPB project repository, where the other plan files it names live. The dashboard and site ranking parts are left out here.

The project now has one model, the office model: ridge on bank, county and age plus log(1 + office jobs within a 10 minute drive). It scores spatial CV R2 0.498 against 0.305 for bank, county and age alone (docs/H1_office_sectors_plan.md). The 8-feature v4 model (0.525) is dropped from every presentation. The aim here is to leave as few arbitrary choices as possible: every fixed number in the office model is either tested below or shown not to matter.

## Setup

- Data: FDIC Summary of Deposits, June 2026, the same 201 Hawaii branches, built with model.load_inputs and model.design.
- Baseline columns: bank dummies (banks with 3 or more branches), county dummies and age_yrs.
- Office model: the baseline columns plus jobs_office_10min (log(1 + LODES 2022 jobs in sectors CNS09 to CNS13 within a 10 minute drive)).
- Spatial CV: model.cv_predict. KMeans with 24 areas on lat and lon, GroupKFold with 8 folds, seeds 0 to 4, out-of-fold predictions averaged over the 5 seeds.
- Back-test: fit on branches opened before 2010 (171), score the 30 opened since (model_compare.backtest).

## Part A: model comparison on the office model's columns

The src/model_compare.py run, with the office model's columns (base plus jobs_office_10min) instead of base plus model.COMPACT_DRIVE.

- Models: linear regression, ridge, lasso, elastic net, KNN (model_compare.MODELS) and the tuned random forest, XGBoost and CatBoost (tuning.py nested spatial random search, 40 draws, 4 inner folds). The untuned tree rows are left out. A baseline row (ridge on bank, county and age) is kept for reference.
- Reported: spatial CV R2 with a 95% bootstrap interval (1,000 resamples of branches), Spearman, MAE in $M, back-test R2, and each model's R2 minus the best linear model's with a paired 95% interval (model.r2_gain_ci, 2,000 resamples).
- Decision rule, unchanged from docs/tree_tuning_plan.md (model_compare.decide): a tuned tree model clearly beats the best linear model only if its paired interval lies entirely above 0 and its back-test R2 is at least the best linear model's. If the interval contains 0, it ties and ridge stays. If it lies below 0, linear beats it. Ridge's own gap to the best linear model is reported the same way.

## Part B: sensitivity of the office gain to each fixed choice

The office gain is office R2 minus baseline R2, both recomputed under the same setting, with a paired 95% bootstrap interval (model.r2_gain_ci, 2,000 resamples, seed 0). One choice changes at a time, the rest stay at the reference (in bold).

| Choice | Settings |
|---|---|
| k-means neighborhoods | 12, 16, **24**, 32, 48 |
| folds | 5, **8**, 10 |
| minimum branches for a bank to get its own column | 1, 2, **3**, 5 |
| office jobs as | **log(1 + count)**, raw count |
| back-test cutoff year | 2005 (43 new branches), **2010** (30), 2015 (18) |

For the back-test rows the gain is back-test R2 of the office model minus back-test R2 of the baseline, both fit on branches opened before the cutoff, with the interval from resampling the new branches. Both back-test R2 values are reported.

Pass bar, set before running: the gain is at least +0.05 and its 95% interval lies above 0 under every setting. Every setting that fails is reported. Verdict: "the office gain is robust to every fixed choice" if all pass, otherwise "the office gain depends on" the failing settings.

## Fixed numbers that are no longer choices

- 1.5 km and 4 km: the straight-line radii (features.RADII_KM) are not used by the office model. Its only location feature is a drive-time count.
- Missing values: office jobs have none. Tracts with no LODES jobs count as 0 (features.load_tracts fills them), so every branch gets a count. The median fill in model.design has nothing to fill for the office model's columns.
- Open dates: checked on 2026-11-26 before this plan, 0 of the 201 branches lack an open date, so age_yrs is never median-filled.
- Road speeds: the road speeds in roads.SPEED_KMH scale every drive time. A uniform change in speed (say 10% slower everywhere) is the same as a different drive-time cutoff (10 minutes at the slower speed is 9 minutes at the old one), which docs/H1_drive_time_plan.md already covers: 5 and 10 minutes tie, and longer drives fit worse.
- 10 minutes itself: tested in docs/H1_drive_time_plan.md (10 best, 5 within noise).
- Not tested here and stated as fixed: the number of CV seeds (5) and the ridge penalty grid (chosen inside each training fold).

## Outputs

Code: src/office_only.py. Outputs in results/office_only/: model_comparison.csv, tree_tuning_choices.csv, model_comparison.png, sensitivity.csv and sensitivity.png.

## Results (SLURM job 15641337, run 2026-11-26 16:10 to 16:25 HST, sandbox node cn-03-33-01, 16 cores)

The figures were redrawn afterwards from the saved tables (office_only.py plot) with clearer labels and titles. No number changed. The reference rows reproduce the earlier runs: office model 0.498, baseline 0.305, gain +0.193 (+0.099 to +0.296).

### Part A: no model type clearly beats ridge

| Model | Spatial CV R2 (95%) | Back-test R2 (30 new branches) | Minus ridge, the best linear (95%) | Rule |
|---|---|---|---|---|
| Ridge (the office model) | 0.498 (0.366 to 0.605) | 0.119 | reference | |
| Elastic net | 0.491 (0.371 to 0.592) | 0.135 | -0.006 (-0.024 to +0.013) | |
| Linear regression | 0.488 (0.349 to 0.607) | 0.139 | -0.010 (-0.046 to +0.022) | |
| Lasso | 0.487 (0.374 to 0.580) | 0.135 | -0.011 (-0.043 to +0.025) | |
| Random forest, tuned | 0.457 (0.338 to 0.549) | 0.068 | -0.041 (-0.123 to +0.036) | ties |
| CatBoost, tuned | 0.436 (0.311 to 0.537) | 0.052 | -0.061 (-0.141 to +0.012) | ties |
| XGBoost, tuned | 0.432 (0.317 to 0.524) | 0.139 | -0.066 (-0.141 to +0.007) | ties |
| KNN | 0.389 (0.268 to 0.498) | -0.085 | -0.109 (-0.189 to -0.020) | |
| Baseline (bank, county, age) | 0.305 (0.132 to 0.444) | 0.088 | -0.193 (-0.296 to -0.099) | |

- Ridge is the best linear model, and every tuned tree model ties with it under the rule (paired interval contains 0). KNN is clearly worse. Ridge stays.
- On the back-test, ridge (0.119) sits a little below linear regression, lasso, elastic net and XGBoost (0.135 to 0.139). With 30 new branches these gaps are noise.

### Part B: the office gain holds under every CV setting, but not clearly on the back-test

| Choice | Setting | Office R2 | Baseline R2 | Gain (95%) | Pass |
|---|---|---|---|---|---|
| neighborhoods | 12 | 0.496 | 0.238 | +0.258 (+0.156 to +0.366) | yes |
| neighborhoods | 16 | 0.497 | 0.268 | +0.230 (+0.119 to +0.354) | yes |
| neighborhoods | **24** | 0.498 | 0.305 | +0.193 (+0.099 to +0.296) | yes |
| neighborhoods | 32 | 0.503 | 0.314 | +0.190 (+0.091 to +0.296) | yes |
| neighborhoods | 48 | 0.499 | 0.365 | +0.134 (+0.069 to +0.207) | yes |
| folds | 5 | 0.501 | 0.324 | +0.177 (+0.092 to +0.271) | yes |
| folds | **8** | 0.498 | 0.305 | +0.193 (+0.099 to +0.296) | yes |
| folds | 10 | 0.498 | 0.302 | +0.196 (+0.103 to +0.298) | yes |
| bank column at | 1+ branches | 0.474 | 0.287 | +0.187 (+0.103 to +0.283) | yes |
| bank column at | 2+ branches | 0.474 | 0.305 | +0.169 (+0.094 to +0.252) | yes |
| bank column at | **3+ branches** | 0.498 | 0.305 | +0.193 (+0.099 to +0.296) | yes |
| bank column at | 5+ branches | 0.497 | 0.302 | +0.195 (+0.112 to +0.290) | yes |
| office jobs as | **log count** | 0.498 | 0.305 | +0.193 (+0.099 to +0.296) | yes |
| office jobs as | raw count | 0.402 | 0.305 | +0.097 (+0.034 to +0.166) | yes |
| back-test cutoff | since 2005 (43) | 0.114 | 0.072 | +0.042 (-0.095 to +0.187) | no |
| back-test cutoff | **since 2010 (30)** | 0.119 | 0.088 | +0.032 (-0.100 to +0.179) | no |
| back-test cutoff | since 2015 (18) | 0.367 | 0.260 | +0.107 (-0.011 to +0.284) | no |

Verdict, by the rule set before the run: the office gain depends on the back-test cutoff (2005, 2010 and 2015 all fail).

- All 14 spatial CV settings pass, with gains from +0.097 to +0.258 and every interval above 0. The office model's own R2 barely moves (0.474 to 0.503). What moves is the baseline: with more, smaller neighborhoods held out, bank, county and age score higher (0.238 at 12 to 0.365 at 48), so the gain shrinks.
- Logging the count matters: the raw count halves the gain (+0.097), though it still passes.
- On branches opened after the cutoff, office jobs add +0.03 to +0.11, and every interval reaches below 0. These are 18 to 43 branches. This is not new with the office-only model: the 8-feature v4 model scored 0.139 on the same 2010 back-test against the baseline's 0.088 (+0.051). Neither model predicts new branches well (R2 0.07 to 0.37), and new branches are a small, young group whose deposits are still growing.
