"""H1 office jobs at drive times of 5 to 30 minutes, one radius per model, compared with 10 minutes."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import model as M
import office_sectors as O

OUT = M.OUT / "drive_time"
MINUTES = (5, 10, 15, 20, 25, 30)
REF = 10
ALPHA = 0.05
JOBS = {"office": "jobs_office", "all": "jobs"}
EXISTING = {"office": O.OFFICE, "all": "jobs_10min"}
COLORS = {**O.COLORS, "office": "#2A78D6", "all": "#59636E", "ink": "#1F2328"}
TIERS = ("10 minutes is the best radius", "10 minutes is within noise of the best",
         "Another radius is clearly better")
TITLES = dict(zip(TIERS, ("Office jobs within a 10 minute drive fit best, and longer drives fit worse",
                          "Office jobs within a 10 minute drive fit about as well as any drive time",
                          "Another drive time fits office jobs better than 10 minutes")))


def tract_jobs(tracts):
    """Office and all LODES jobs per tract, in tract order."""
    return pd.DataFrame({k: tracts[col].to_numpy() for k, col in JOBS.items()})


def radius_sums(mins, jobs, radii=MINUTES):
    """Jobs of each kind within each drive time, keyed job_minutes, from one minutes matrix."""
    return pd.DataFrame({f"{k}_{m}": (mins <= m).astype(float) @ jobs[k].to_numpy()
                         for k in jobs for m in radii})


def seed_winners(y, runs, keys):
    """Key with the highest R2 in each seed."""
    return [max(keys, key=lambda k, s=s: r2_score(y, runs[k][s])) for s in range(M.N_SEEDS)]


def radii_table(y, runs):
    """R2 per radius and job type, with paired bootstrap intervals of R2(m) minus R2(10)."""
    avg = {k: np.mean(v, 0) for k, v in runs.items()}
    q = 100 * ALPHA / 2 / (len(MINUTES) - 1)
    rows = [{"key": "baseline", "job": "none", "minutes": np.nan, "R2": r2_score(y, avg["baseline"])}]
    for job in JOBS:
        keys = [f"{job}_{m}" for m in MINUTES]
        ref = f"{job}_{REF}"
        diffs = O.paired_diffs(y, avg[ref], {k: avg[k] for k in keys})
        best = seed_winners(y, runs, keys)
        for k, m in zip(keys, MINUTES):
            d = -diffs[k]
            rows.append({"key": k, "job": job, "minutes": m, "R2": r2_score(y, avg[k]),
                         "diff_vs_10": r2_score(y, avg[k]) - r2_score(y, avg[ref]),
                         "lo95": np.percentile(d, 2.5), "hi95": np.percentile(d, 97.5),
                         "lo_bonf": np.percentile(d, q), "hi_bonf": np.percentile(d, 100 - q),
                         "seeds_best": best.count(k)})
    return pd.DataFrame(rows).astype({"minutes": "Int64", "seeds_best": "Int64"})


def verdict(res):
    """Verdict tier for office jobs from the radius table."""
    off = res[res.job == "office"].set_index("minutes")
    if off.R2.idxmax() == REF:
        return TIERS[0]
    return TIERS[2] if (off.lo_bonf > 0).any() else TIERS[1]


def plot(res, path, title):
    """R2 against drive time for office jobs with 95% bars, all jobs, and the baseline."""
    ink = COLORS["ink"]
    off, alljobs = res[res.job == "office"], res[res.job == "all"]
    base = res.loc[res.key == "baseline", "R2"].iloc[0]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axhline(base, color=COLORS["muted"], lw=1.5, ls="--", zorder=1)
    ax.text(5, base + 0.004, "No job feature (bank, county, age)", color=ink, fontsize=10,
            va="bottom")
    ax.plot(alljobs.minutes, alljobs.R2, color=COLORS["all"], lw=1.6, alpha=0.6, marker="o", ms=6,
            zorder=2, label="All jobs")
    err = np.clip([off.diff_vs_10 - off.lo95, off.hi95 - off.diff_vs_10], 0, None)
    ax.errorbar(off.minutes, off.R2, yerr=err, color=COLORS["office"], lw=2.5, marker="o", ms=9,
                mec="white", mew=2, capsize=5, elinewidth=1.8, zorder=3,
                label="Office jobs, with the 95% range of the change from 10 minutes")
    ax.annotate("Used now", (REF, off.R2[off.minutes == REF].iloc[0]), (0, 14),
                textcoords="offset points", ha="center", fontsize=10, fontweight="bold", color=ink)
    ax.set_ylim(base - 0.03, (off.R2 + err[1]).max() + 0.05)
    _style(fig, ax, title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _style(fig, ax, title):
    """Legend, ticks, axis titles, chart title and grid for the radius figure."""
    ink = COLORS["ink"]
    handles, labels = ax.get_legend_handles_labels()
    leg = ax.legend(handles[::-1], labels[::-1], loc="upper right", frameon=False, fontsize=10.5)
    for text, job in zip(leg.get_texts(), ["office", "all"]):
        text.set_color(COLORS[job])
    leg.get_texts()[0].set_fontweight("bold")
    ax.set_xticks(MINUTES, [str(m) for m in MINUTES], fontsize=10, color=ink)
    ax.set_xlim(3.5, max(MINUTES) + 1.5)
    ax.tick_params(axis="y", labelsize=10, labelcolor=ink)
    ax.set_xlabel("Drive time from the branch, in minutes", fontweight="bold", color=ink,
                  fontsize=12)
    ax.set_ylabel("Model fit, R² on held-out neighborhoods", fontweight="bold", color=ink,
                  fontsize=12, rotation=90)
    fig.suptitle(title, fontweight="bold", color=ink, fontsize=13, x=0.02, ha="left")
    ax.grid(axis="y", color=COLORS["grid"], lw=0.8, zorder=0)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()


def main():
    """Fit the baseline and one model per radius and job type under spatial CV, then report."""
    t, tracts, _, extra = M.load_inputs()
    y = t.log_dep.to_numpy()
    sums = radius_sums(extra["roads"].minutes(t, tracts), tract_jobs(tracts))
    x = M.design(t, M.bank_list(t))
    for job, col in EXISTING.items():
        assert np.allclose(np.log1p(sums[f"{job}_{REF}"]), x[col]), f"{job} sums do not reproduce {col}"
    base = M.base_cols(x)
    mats = {"baseline": x[base]}
    mats.update({k: x[base].assign(jobs_near=np.log1p(v.to_numpy())) for k, v in sums.items()})
    runs = {k: O.runs_for(M.ridge, xm, y, t) for k, xm in mats.items()}
    report(y, runs)


def report(y, runs):
    """Write the radius table and figure, and print the verdict and the seed winners."""
    res = radii_table(y, runs)
    tier = verdict(res)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "radii.csv", index=False, float_format="%.4f")
    plot(res, OUT / "radii.png", TITLES[tier])
    print(f"n={len(y)} seeds={M.N_SEEDS} boot={O.N_BOOT}")
    print(f"Verdict: {tier}")
    print(res.round(3).to_string(index=False))
    for job in JOBS:
        win = seed_winners(y, runs, [f"{job}_{m}" for m in MINUTES])
        print(f"{job} best radius by seed: {[k.split('_')[1] for k in win]}")


if __name__ == "__main__":
    main()
