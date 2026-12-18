"""Train the office jobs model and the bank, county and age baseline, and score both on held-out neighborhoods."""
import re

import lightgbm as lgb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import features as F
from roads import Roads

matplotlib.use("Agg")

OUT = F.ROOT / "results"
YEAR = 2026
N_FOLDS = 8
N_SEEDS = 5
N_AREAS = 24
COUNTIES = ["001", "003", "007", "009"]
LGB_PARAMS = {"n_estimators": 400, "learning_rate": 0.03, "num_leaves": 8,
              "min_child_samples": 10, "subsample": 0.8, "subsample_freq": 1,
              "colsample_bytree": 0.7, "reg_lambda": 1.0, "verbose": -1}
MCCULLY_ADDR = "2002 S King"
OFFICE = f"jobs_office_{F.DRIVE_MIN}min"
BASELINE = "Baseline: bank, county and age"
PRIMARY = "Office model: baseline plus office jobs within a 10 minute drive"


def design(df, banks):
    """Model matrix: age, jobs within the drive time (log), bank and county indicators."""
    cols = [c for c in df.columns if c.endswith("min") or c == "age_yrs"]
    x = df[cols].copy()
    for c in cols:
        if c.startswith("jobs"):
            x[c] = np.log1p(x[c])
    for b in banks:
        x["bank=" + re.sub(r"\W+", "_", b).strip("_")] = (df["bank"] == b).astype(float)
    for c in COUNTIES:
        x[f"county={c}"] = (df["county"] == c).astype(float)
    return x.fillna(x.median())


def base_cols(x):
    """Baseline columns of a design matrix: age, bank and county."""
    return [c for c in x.columns if c.startswith(("bank=", "county=")) or c == "age_yrs"]


def bank_list(t, min_n=3):
    """Banks with at least min_n training branches, which get their own indicator."""
    return sorted(t.bank.value_counts()[lambda s: s >= min_n].index)


def ridge():
    """Standardized ridge with CV-chosen penalty."""
    return make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 30)))


def gbm():
    """Small, regularized LightGBM regressor."""
    return lgb.LGBMRegressor(**LGB_PARAMS)


def area_groups(latlon, seed, n_areas=N_AREAS):
    """Neighborhood label for each branch, from k-means on location."""
    return KMeans(n_areas, n_init=10, random_state=seed).fit_predict(latlon)


def spatial_folds(latlon, seed, n_areas=N_AREAS, n_folds=N_FOLDS):
    """Train and test indices that hold out whole k-means neighborhoods."""
    groups = area_groups(latlon, seed, n_areas)
    return list(GroupKFold(n_folds).split(latlon, groups=groups))


def oof_predict(make, x, y, folds):
    """Out-of-fold predictions over the given train and test indices."""
    oof = np.zeros(len(y))
    for tr, te in folds:
        oof[te] = make().fit(x.iloc[tr], y[tr]).predict(x.iloc[te])
    return oof


def cv_predict(make, x, y, latlon, seed):
    """Out-of-fold predictions, holding out whole neighborhoods (k-means on location)."""
    return oof_predict(make, x, y, spatial_folds(latlon, seed))


def pairwise_accuracy(y, p):
    """Share of branch pairs whose deposit order the prediction gets right."""
    i, j = np.triu_indices(len(y), 1)
    keep = y[i] != y[j]
    return np.mean(np.sign(y[i] - y[j])[keep] == np.sign(p[i] - p[j])[keep])


def run_cv(t, x, y):
    """Score the baseline and the office model under spatial CV; return the table and OOF predictions."""
    base = base_cols(x)
    models = {BASELINE: (ridge, base), PRIMARY: (ridge, base + [OFFICE])}
    rows, oof = [], {}
    for name, (make, cols) in models.items():
        runs = [cv_predict(make, x[cols], y, t[["lat", "lon"]], s) for s in range(N_SEEDS)]
        p = np.mean(runs, 0)
        oof[name] = p
        rows.append({"model": name, "R2_log": r2_score(y, p),
                     "R2_seed_sd": np.std([r2_score(y, r) for r in runs]),
                     "MAE_log": mean_absolute_error(y, p),
                     "median_abs_pct_err": np.median(np.abs(np.exp(p - y) - 1)) * 100,
                     "spearman": spearmanr(y, p)[0],
                     "pairwise_acc": pairwise_accuracy(y, p)})
    return pd.DataFrame(rows), oof, models


def r2_gain_ci(y, p_model, p_base, n_boot=2000, seed=0):
    """Bootstrap 95% interval for the R2 gain of p_model over p_base."""
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        gains.append(r2_score(y[i], p_model[i]) - r2_score(y[i], p_base[i]))
    return np.percentile(gains, [2.5, 97.5])


def plot_fit(t, path):
    """Actual vs out-of-fold predicted deposits, McCully highlighted."""
    mc = t[t.ADDRESBR.str.contains(MCCULLY_ADDR, na=False)]
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(t.oof_pred_dep / 1e3, t.deposits / 1e3, s=12, alpha=0.6)
    ax.scatter(mc.oof_pred_dep / 1e3, mc.deposits / 1e3, c="tab:red", s=50, label="McCully (CPB)")
    ax.plot([5, 1500], [5, 1500], "k--", lw=0.8)
    ax.set(xscale="log", yscale="log")
    ax.set_xlabel("Predicted on held-out neighborhoods ($M)", fontweight="bold", color="black")
    ax.set_ylabel("Actual deposits ($M)", fontweight="bold", color="black")
    ax.set_title(f"Office jobs model, branches in June {YEAR}", fontweight="bold", color="black")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_importance(final, cols):
    """Write the absolute standardized ridge coefficients, largest first."""
    imp = pd.Series(final[-1].coef_, cols).abs().sort_values(ascending=False)
    imp.to_csv(OUT / "feature_importance.csv")
    print("\ntop features:", imp.head(8).index.tolist())


def save_branch_fit(t, oof_best):
    """Attach out-of-fold predictions to t and write actual vs predicted per branch."""
    t["oof_pred_dep"] = np.exp(oof_best)
    t["actual_over_pred"] = t.deposits / t.oof_pred_dep
    t[["bank", "branch", "ADDRESBR", "CITYBR", "deposits", "oof_pred_dep", "actual_over_pred",
       "age_yrs"]].sort_values("actual_over_pred").to_csv(
        OUT / "branch_actual_vs_predicted.csv", index=False)


def evaluate(t, x, y):
    """Spatial CV of both models and the R2 gain interval; return the office model and a summary."""
    cv, oof, models = run_cv(t, x, y)
    cv.to_csv(OUT / "cv_results.csv", index=False)
    print(cv.round(3).to_string(index=False))
    save_branch_fit(t, oof[PRIMARY])
    gain = r2_gain_ci(y, oof[PRIMARY], oof[BASELINE])
    summary = {"model": PRIMARY, "R2_model": cv.loc[cv.model == PRIMARY, "R2_log"].iloc[0],
               "R2_baseline": cv.loc[cv.model == BASELINE, "R2_log"].iloc[0],
               "R2_gain_ci95_low": gain[0], "R2_gain_ci95_high": gain[1]}
    return models[PRIMARY], summary


def load_inputs(year=YEAR):
    """Training table, tracts, branches and the road network (as extra["roads"])."""
    roads = Roads(F.load_tracts()[["lat", "lon"]])
    return (*F.training_table(year, roads), {"roads": roads})


def main():
    """Run CV, fit the office model on every branch, write tables and the fit figure."""
    OUT.mkdir(exist_ok=True)
    t, *_ = load_inputs()
    x, y = design(t, bank_list(t)), t["log_dep"].to_numpy()
    (make, cols), summary = evaluate(t, x, y)
    pd.Series(summary).to_csv(OUT / "model_summary.csv", header=["value"])
    print("\n" + pd.Series(summary).to_string())
    save_importance(make().fit(x[cols], y), cols)
    plot_fit(t, OUT / "actual_vs_predicted.png")


if __name__ == "__main__":
    main()
