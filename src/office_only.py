"""The office model against other model types, and its gain under each fixed choice changed one at a time."""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import model as M
import model_compare as MC
import office_sectors as O

OUT = M.OUT / "office_only"
OFFICE = O.OFFICE
MIN_GAIN = 0.05
UNTUNED = ("Random Forest", "XGBoost", "CatBoost")
COMPARE = {k: v for k, v in MC.MODELS.items() if k not in UNTUNED}
REF = {"areas": M.N_AREAS, "folds": M.N_FOLDS, "min_bank": 3, "office": "log",
       "cutoff": MC.BACKTEST_YEAR}
SETTINGS = {"areas": (12, 16, 24, 32, 48), "folds": (5, 8, 10), "min_bank": (1, 2, 3, 5),
            "office": ("log", "raw"), "cutoff": (2005, 2010, 2015)}
COLORS = {"blue": "#2A78D6", "gray": "#59636E", "ink": "#1F2328", "grid": "#D8DEE4",
          "light": "#9EA7B3"}


def gain_row(y, p_office, p_base):
    """R2 of both models and the office gain with its paired 95% bootstrap interval."""
    lo, hi = M.r2_gain_ci(y, p_office, p_base)
    r2o, r2b = r2_score(y, p_office), r2_score(y, p_base)
    return {"R2_office": r2o, "R2_baseline": r2b, "gain": r2o - r2b, "lo": lo, "hi": hi}


def cv_gain(t, x, y, split):
    """Office gain under spatial CV with split = (neighborhoods, folds), seeds averaged."""
    base, preds = M.base_cols(x), {"office": [], "base": []}
    for s in range(M.N_SEEDS):
        folds = M.spatial_folds(t[["lat", "lon"]], s, *split)
        preds["office"].append(M.oof_predict(M.ridge, x[base + [OFFICE]], y, folds))
        preds["base"].append(M.oof_predict(M.ridge, x[base], y, folds))
    return {**gain_row(y, np.mean(preds["office"], 0), np.mean(preds["base"], 0)), "n_test": len(y)}


def backtest_gain(t, x, y, year):
    """Office gain on branches opened since year, both models fit on the older branches."""
    new, base = MC.opened_since(t, year), M.base_cols(x)
    p = {k: M.ridge().fit(x.loc[~new, c], y[~new]).predict(x.loc[new, c])
         for k, c in (("office", base + [OFFICE]), ("base", base))}
    return {**gain_row(y[new], p["office"], p["base"]), "n_test": int(new.sum())}


def variant(t, x, choice, value):
    """Design matrix and (neighborhoods, folds) for one changed setting."""
    split = {"areas": (value, M.N_FOLDS), "folds": (M.N_AREAS, value)}.get(
        choice, (M.N_AREAS, M.N_FOLDS))
    if choice == "min_bank":
        x = M.design(t, M.bank_list(t, value))
    if choice == "office" and value == "raw":
        x = x.assign(**{OFFICE: t[OFFICE].to_numpy()})
    return x, split


def sensitivity(t, y):
    """Office gain with one fixed choice changed at a time, and whether it clears the bar."""
    x, rows = M.design(t, M.bank_list(t)), []
    for choice, values in SETTINGS.items():
        for v in values:
            if choice == "cutoff":
                r = backtest_gain(t, x, y, v)
            else:
                xv, split = variant(t, x, choice, v)
                r = cv_gain(t, xv, y, split)
            rows.append({"choice": choice, "setting": str(v), "reference": v == REF[choice], **r})
    res = pd.DataFrame(rows)
    res["passes"] = (res.gain >= MIN_GAIN) & (res.lo > 0)
    return res


def robustness(sens):
    """Part B verdict from the sensitivity table."""
    fails = sens[~sens.passes]
    if fails.empty:
        return "the office gain is robust to every fixed choice"
    return "the office gain depends on " + ", ".join(f"{r.choice} = {r.setting}"
                                                    for r in fails.itertuples())


def part_a(t, x, y):
    """Every model type on the office model's columns, with the tie rule against linear."""
    res, ch = MC.evaluate(t, x, y, features=[OFFICE], models=COMPARE)
    res["verdict"] = res.model.map(MC.decide(res))
    return res, ch


def _style(fig, ax, title, labels):
    """Axis titles, chart title, grid and frame in the deck style."""
    ink = COLORS["ink"]
    ax.set_xlabel(labels[0], fontweight="bold", color=ink, fontsize=12)
    ax.set_ylabel(labels[1], fontweight="bold", color=ink, fontsize=12, rotation=90)
    ax.tick_params(colors=ink, labelsize=10)
    ax.grid(axis="x", color=COLORS["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.suptitle(title, fontweight="bold", color=ink, fontsize=13, x=0.02, ha="left")
    fig.tight_layout()


MODEL_LABELS = {"Baseline (bank + county + age, ridge)": "No job feature (bank, county, age)",
                "Ridge": "Ridge (the office model)", "Random Forest (tuned)": "Random forest",
                "XGBoost (tuned)": "XGBoost", "CatBoost (tuned)": "CatBoost"}


def models_title(res):
    """Chart title from the tie rule: does any model clearly beat ridge?"""
    r = res.set_index("model")
    ridge_ties = r.r2_vs_best_linear_lo["Ridge"] <= 0
    switch = r.verdict.eq("clearly beats the best linear model, switch").any()
    if ridge_ties and not switch:
        return "No model type clearly beats ridge, the simplest one"
    return "A more complex model predicts deposits better than ridge"


def plot_models(res, path):
    """Spatial CV R2 with 95% bars and back-test R2 for each model type."""
    d = res.sort_values("r2").reset_index(drop=True)
    is_ridge = (d.model == "Ridge").to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True,
                             gridspec_kw={"width_ratios": [3, 2]})
    yy = np.arange(len(d))
    color = np.where(is_ridge, COLORS["blue"], COLORS["gray"])
    axes[0].hlines(yy, d.r2_lo, d.r2_hi, color=color, lw=2, alpha=0.45)
    for ax, col in zip(axes, ["r2", "bt_r2"]):
        ax.scatter(d[col], yy, s=70, c=color, edgecolors="white", linewidths=2, zorder=3)
        for yi, v in zip(yy, d[col]):
            ax.annotate(f"{v:.2f}", (v, yi), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=9, color=COLORS["ink"])
    axes[0].set_yticks(yy, [MODEL_LABELS.get(m, m) for m in d.model])
    axes[0].get_yticklabels()[int(np.flatnonzero(is_ridge)[0])].set_fontweight("bold")
    axes[0].set_ylim(-0.6, len(d) - 0.4)
    axes[1].axvline(0, color=COLORS["ink"], lw=0.8)
    pad = 0.15 * (d.bt_r2.max() - min(d.bt_r2.min(), 0))
    axes[1].set_xlim(min(d.bt_r2.min(), 0) - pad, d.bt_r2.max() + pad)
    title = models_title(res)
    _style(fig, axes[0], title, ("Model fit, R² on held-out neighborhoods", "Model type"))
    _style(fig, axes[1], title, (f"R² on branches opened since {MC.BACKTEST_YEAR}", ""))
    fig.savefig(path, dpi=150)
    plt.close(fig)


CHOICE_LABELS = {
    "areas": lambda v: f"{v} neighborhoods held out",
    "folds": lambda v: f"{v} folds",
    "min_bank": lambda v: f"Bank column at {v}+ branches",
    "office": lambda v: "Office jobs, raw count" if v == "raw" else "Office jobs, log count",
    "cutoff": lambda v: f"Back-test, branches new since {v}",
}


def sensitivity_title(sens):
    """Chart title naming where the office gain falls short of the bar."""
    fails = set(sens.choice[~sens.passes])
    if not fails:
        return "Office jobs add fit under every setting we tried"
    if fails == {"cutoff"}:
        return "Office jobs add fit under every setting, but not clearly on newly opened branches"
    return "Office jobs add fit under most settings, not all"


def plot_sensitivity(sens, path):
    """Office gain with 95% bars for every setting, grouped by the choice changed."""
    d = sens.iloc[::-1].reset_index(drop=True)
    yy = np.arange(len(d)) + d.choice.ne(d.choice.shift()).cumsum().to_numpy() * 0.6
    color = np.where(d.reference, COLORS["blue"], COLORS["gray"])
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axvline(0, color=COLORS["ink"], lw=0.8)
    ax.axvline(MIN_GAIN, color=COLORS["light"], lw=1.5, ls="--")
    ax.text(MIN_GAIN, yy.max() + 0.9, " Pass bar +0.05", color=COLORS["ink"], fontsize=10,
            va="bottom")
    ax.hlines(yy, d.lo, d.hi, color=color, lw=2.2)
    ax.scatter(d.gain, yy, s=70, c=color, edgecolors="white", linewidths=2, zorder=3)
    labels = [CHOICE_LABELS[c](v) + (" (used)" if r else "")
              for c, v, r in zip(d.choice, d.setting, d.reference)]
    ax.set_yticks(yy, labels)
    for tick, ref in zip(ax.get_yticklabels(), d.reference):
        tick.set_fontweight("bold" if ref else "normal")
    ax.set_ylim(yy.min() - 0.8, yy.max() + 1.6)
    _style(fig, ax, sensitivity_title(sens),
           ("Gain in model fit from office jobs (R² with minus without)",
            "Setting changed, one at a time"))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_all():
    """Redraw both figures from the saved tables."""
    plot_models(pd.read_csv(OUT / "model_comparison.csv"), OUT / "model_comparison.png")
    plot_sensitivity(pd.read_csv(OUT / "sensitivity.csv", dtype={"setting": str}),
                     OUT / "sensitivity.png")


def main():
    """Run the sensitivity checks and the model comparison, then plot."""
    OUT.mkdir(parents=True, exist_ok=True)
    t, *_ = M.load_inputs()
    x, y = M.design(t, M.bank_list(t)), t["log_dep"].to_numpy()
    sens = sensitivity(t, y)
    sens.to_csv(OUT / "sensitivity.csv", index=False, float_format="%.4f")
    print(f"\nPart B: {robustness(sens)}\n{sens.round(3).to_string(index=False)}", flush=True)
    res, ch = part_a(t, x, y)
    res.round(3).to_csv(OUT / "model_comparison.csv", index=False)
    ch.round(4).to_csv(OUT / "tree_tuning_choices.csv", index=False)
    cols = ["model", "r2", "r2_lo", "r2_hi", "bt_r2", "bt_n", "r2_vs_best_linear",
            "r2_vs_best_linear_lo", "r2_vs_best_linear_hi", "verdict"]
    print(res[cols].round(3).to_string(index=False))
    plot_all()


if __name__ == "__main__":
    if sys.argv[1:] == ["plot"]:
        plot_all()
    else:
        main()
