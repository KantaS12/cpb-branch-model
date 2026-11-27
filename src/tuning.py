"""Nested spatial hyperparameter search for the tree models in the model comparison."""
import os

from catboost import CatBoostRegressor
from scipy.stats import loguniform, uniform
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from xgboost import XGBRegressor

import model as M

N_ITER = 40
INNER_FOLDS = 4
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))

SPACES = {
    "Random Forest": (
        lambda: RandomForestRegressor(n_jobs=1, random_state=0),
        {"n_estimators": [300, 600], "max_depth": [3, 4, 6, 8, None],
         "min_samples_leaf": [1, 2, 3, 5, 8, 12], "max_features": [0.2, 0.33, 0.5, 0.7, 1.0],
         "max_samples": [0.5, 0.7, 0.9, None]}),
    "XGBoost": (
        lambda: XGBRegressor(n_jobs=1, random_state=0),
        {"n_estimators": [100, 200, 400, 700, 1000], "learning_rate": loguniform(0.01, 0.2),
         "max_depth": [1, 2, 3, 4, 5, 6], "min_child_weight": [1, 2, 5, 10, 20],
         "subsample": uniform(0.5, 0.5), "colsample_bytree": uniform(0.4, 0.6),
         "reg_lambda": loguniform(0.1, 100), "reg_alpha": loguniform(0.001, 10)}),
    "CatBoost": (
        lambda: CatBoostRegressor(bootstrap_type="Bernoulli", verbose=0, random_seed=0,
                                  thread_count=1, allow_writing_files=False),
        {"iterations": [200, 400, 700, 1000], "learning_rate": loguniform(0.01, 0.2),
         "depth": [2, 3, 4, 5, 6, 8], "l2_leaf_reg": loguniform(1, 30),
         "subsample": uniform(0.5, 0.5), "rsm": uniform(0.4, 0.6),
         "random_strength": loguniform(0.1, 10)}),
}


class SpatialSearch:
    """Random search with an inner CV grouped by k-means areas, then refit on all rows."""

    def __init__(self, name, latlon, log):
        self.base, self.space = SPACES[name]
        self.latlon, self.log = latlon, log
        self.best_ = self.search_ = None

    def fit(self, x, y):
        """Pick hyperparameters on spatial inner folds of x, then refit the best."""
        k = round(M.N_AREAS * len(x) / len(self.latlon))
        groups = KMeans(k, n_init=10, random_state=0).fit_predict(self.latlon.loc[x.index])
        search = RandomizedSearchCV(self.base(), self.space, n_iter=N_ITER, scoring="r2",
                                    cv=GroupKFold(INNER_FOLDS), n_jobs=N_JOBS, random_state=0)
        search.fit(x, y, groups=groups)
        self.best_, self.search_ = search.best_estimator_, search
        self.log.append({**search.best_params_, "inner_r2": search.best_score_,
                         "n_train": len(x)})
        return self

    def predict(self, x):
        """Predict with the refit best model."""
        return self.best_.predict(x)


def factory(name, latlon, log):
    """Zero-argument maker of a SpatialSearch, as cv_predict expects."""
    return lambda: SpatialSearch(name, latlon, log)


def tuned_models(latlon, logs):
    """Factories for the tuned tree models, each logging its choices into logs[label]."""
    out = {}
    for name in SPACES:
        label = f"{name} (tuned)"
        logs[label] = []
        out[label] = factory(name, latlon, logs[label])
    return out
