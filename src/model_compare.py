"""Model types, scores and the new-branch back-test used to compare models under spatial CV."""
import time

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

import model as M
import tuning as T

BACKTEST_YEAR = 2010
N_BOOT = 1000
LINEAR = ["Linear regression", "Ridge", "Lasso", "Elastic Net"]


def scaled(est):
    """Standardize, then fit est."""
    return lambda: make_pipeline(StandardScaler(), est())


MODELS = {
    "Baseline (bank + county + age, ridge)": None,
    "Linear regression": scaled(LinearRegression),
    "Ridge": M.ridge,
    "Lasso": scaled(lambda: LassoCV(cv=5, max_iter=50000, random_state=0)),
    "Elastic Net": scaled(lambda: ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=5, max_iter=50000,
                                               random_state=0)),
    "Random Forest": lambda: RandomForestRegressor(500, min_samples_leaf=3, max_features=0.5,
                                                   n_jobs=4, random_state=0),
    "XGBoost": lambda: XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=3,
                                    min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
                                    reg_lambda=1.0, n_jobs=4, random_state=0),
    "CatBoost": lambda: CatBoostRegressor(iterations=600, depth=4, learning_rate=0.03,
                                          verbose=0, random_seed=0, thread_count=4),
    "K-Nearest Neighbors": scaled(lambda: GridSearchCV(
        KNeighborsRegressor(weights="distance"), {"n_neighbors": [5, 10, 15, 20, 30]}, cv=5)),
}


def metrics(y, p):
    """R2, Spearman and MAE in $M for log-deposit truth y and prediction p."""
    return {"r2": r2_score(y, p), "spearman": spearmanr(y, p).statistic,
            "mae_musd": mean_absolute_error(np.exp(y), np.exp(p)) / 1000}


def boot_ci(y, p, seed=0):
    """95% bootstrap intervals for each metric."""
    rng = np.random.default_rng(seed)
    draws = [metrics(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(N_BOOT))]
    d = pd.DataFrame(draws)
    return {f"{k}_lo": d[k].quantile(0.025) for k in d} | {f"{k}_hi": d[k].quantile(0.975) for k in d}


def spatial_cv(make, x, y, t):
    """Seed-averaged out-of-fold predictions."""
    return np.mean([M.cv_predict(make, x, y, t[["lat", "lon"]], s) for s in range(M.N_SEEDS)], 0)


def opened_since(t, year=BACKTEST_YEAR):
    """Mask of branches opened in or after year."""
    return (t["age_yrs"] < M.YEAR + 0.5 - year).to_numpy()


def backtest(make, x, y, t):
    """Fit on branches opened before BACKTEST_YEAR, score the ones opened since."""
    new = opened_since(t)
    p = make().fit(x[~new], y[~new]).predict(x[new])
    return {f"bt_{k}": v for k, v in metrics(y[new], p).items()} | {"bt_n": int(new.sum())}


def evaluate(t, x, y, features, models):
    """Spatial CV and back-test metrics for every model on base plus features, plus the tuned trees' choices."""
    base = M.base_cols(x)
    logs = {}
    models = models | T.tuned_models(t[["lat", "lon"]], logs)
    rows, oofs = [], {}
    for name, make in models.items():
        start = time.time()
        cols = base if make is None else base + list(features)
        make = make or M.ridge
        oofs[name] = spatial_cv(make, x[cols], y, t)
        rows.append({"model": name, **metrics(y, oofs[name]), **boot_ci(y, oofs[name]),
                     **backtest(make, x[cols], y, t)})
        print(f"{name}: r2 {rows[-1]['r2']:.3f}, {(time.time() - start) / 60:.1f} min",
              flush=True)
    return linear_gap(pd.DataFrame(rows), y, oofs), choices(logs)


def linear_gap(res, y, oofs):
    """Add each model's spatial CV R2 minus the best linear model's, with a paired interval."""
    best = res[res.model.isin(LINEAR)].sort_values("r2").model.iloc[-1]
    gap = [(r2_score(y, oofs[m]) - r2_score(y, oofs[best]), *M.r2_gain_ci(y, oofs[m], oofs[best]))
           for m in res.model]
    res[["r2_vs_best_linear", "r2_vs_best_linear_lo", "r2_vs_best_linear_hi"]] = gap
    return res


def choices(logs):
    """One row per tuned fit: outer seed and fold (or the back-test) and the chosen setting."""
    rows = []
    for label, log in logs.items():
        for i, rec in enumerate(log):
            split = ({"split": "backtest"} if i == len(log) - 1 else
                     {"split": "spatial_cv", "seed": i // M.N_FOLDS, "fold": i % M.N_FOLDS})
            rows.append({"model": label, **split, **rec})
    return pd.DataFrame(rows).convert_dtypes()


def decide(res):
    """Verdict per tuned tree: switch only if it clearly beats the best linear model on both tests."""
    lin = res[res.model.isin(LINEAR)].sort_values("r2").iloc[-1]
    verdicts = {}
    print(f"\nBest linear model: {lin.model} (spatial CV R2 {lin.r2:.3f}, back-test R2 "
          f"{lin.bt_r2:.3f})")
    for _, r in res[res.model.str.endswith("(tuned)")].iterrows():
        if r.r2_vs_best_linear_lo > 0 and r.bt_r2 >= lin.bt_r2:
            verdict = "clearly beats the best linear model, switch"
        elif r.r2_vs_best_linear_hi < 0:
            verdict = "the best linear model beats it"
        else:
            verdict = "ties, the linear conclusion stands"
        print(f"{r.model}: R2 gap {r.r2_vs_best_linear:+.3f} [{r.r2_vs_best_linear_lo:+.3f}, "
              f"{r.r2_vs_best_linear_hi:+.3f}], back-test R2 {r.bt_r2:.3f}: {verdict}")
        verdicts[r.model] = verdict
    return verdicts
