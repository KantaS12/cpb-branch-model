"""H1 narrowed to office jobs: bank, county and age plus one job sector at a time, under spatial CV."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

import features as F
import h1_test as H
import model as M

OUT = M.OUT / "office_sectors"
OFFICE = M.OFFICE
N_BOOT = 10000
ALPHA = 0.05
SECTORS = {
    "CNS01": "Agriculture, forestry, fishing", "CNS02": "Mining", "CNS03": "Utilities",
    "CNS04": "Construction", "CNS05": "Manufacturing", "CNS06": "Wholesale trade",
    "CNS07": "Retail trade", "CNS08": "Transportation and warehousing",
    "CNS09": "Information (software, telecom, media)", "CNS10": "Finance and insurance",
    "CNS11": "Real estate", "CNS12": "Professional, scientific and technical",
    "CNS13": "Management of companies", "CNS14": "Administrative and support",
    "CNS15": "Education", "CNS16": "Health care and social assistance",
    "CNS17": "Arts, entertainment, recreation", "CNS18": "Accommodation and food",
    "CNS19": "Other services", "CNS20": "Public administration",
}
LABELS = {"baseline": "No job feature (bank, county, age)",
          "office": "Office jobs (information, finance, real estate, professional, management)",
          **SECTORS, "total": "All jobs"}
COLORS = {"blue": "#2a78d6", "ink": "#1f2328", "muted": "#59636e", "grid": "#d8dee4"}


def drive_sums(t, tracts, roads):
    """Jobs in each sector, and office jobs combined, within the drive time of each branch."""
    mask = (roads.minutes(t, tracts) <= F.DRIVE_MIN).astype(float)
    return pd.DataFrame(mask @ tracts[[*F.SECTORS, "jobs_office"]].to_numpy(), columns=[*F.SECTORS, "office"])


def runs_for(make, x, y, t):
    """Out-of-fold predictions on the neighborhood folds, one array per seed."""
    return [M.cv_predict(make, x, y, t[["lat", "lon"]], s) for s in range(M.N_SEEDS)]


def designs(x, base, s10):
    """Design matrix of every single job-type model and the references, keyed by name."""
    out = {"baseline": x[base], "office": x[base + [OFFICE]]}
    out.update({code: x[base].assign(jobs_sector_10min=np.log1p(s10[code].to_numpy()))
                for code in SECTORS})
    out["total"] = x[base + ["jobs_10min"]]
    return out


def paired_diffs(y, p_ref, preds, n_boot=N_BOOT, seed=0):
    """Bootstrap draws of R2(p_ref) minus R2(p) for each p in preds, on shared resamples."""
    idx = np.random.default_rng(seed).integers(0, len(y), (n_boot, len(y)))
    yb = y[idx]
    sst = ((yb - yb.mean(1, keepdims=True)) ** 2).sum(1)

    def r2(p):
        return 1 - ((yb - p[idx]) ** 2).sum(1) / sst

    ref = r2(p_ref)
    return {k: ref - r2(p) for k, p in preds.items()}


def sector_table(y, runs, s10):
    """R2, gain over the baseline and the office-minus-sector difference for every model."""
    avg = {k: np.mean(v, 0) for k, v in runs.items()}
    diffs = paired_diffs(y, avg["office"], {k: avg[k] for k in SECTORS})
    q = 100 * ALPHA / 2 / len(SECTORS)
    rows = []
    for k, p in avg.items():
        lo, hi = M.r2_gain_ci(y, p, avg["baseline"])
        row = {"key": k, "label": LABELS[k], "R2": r2_score(y, p),
               "gain": r2_score(y, p) - r2_score(y, avg["baseline"]), "gain_lo": lo, "gain_hi": hi,
               "pairwise": M.pairwise_accuracy(y, p),
               "R2_seed_min": min(r2_score(y, r) for r in runs[k])}
        if k in SECTORS:
            d = diffs[k]
            row.update({"office_minus": r2_score(y, avg["office"]) - row["R2"],
                        "office_minus_lo95": np.percentile(d, 2.5),
                        "office_minus_hi95": np.percentile(d, 97.5),
                        "office_minus_lo_bonf": np.percentile(d, q),
                        "office_minus_hi_bonf": np.percentile(d, 100 - q),
                        "spearman_with_office": spearmanr(s10[k], s10["office"])[0]})
        rows.append(row)
    return pd.DataFrame(rows)


def part_b(res, y, runs):
    """B1, B2, seed ranks and the Part B verdict."""
    singles = res[res.key.isin(["office", *SECTORS])].sort_values("R2", ascending=False)
    sec = res[res.key.isin(SECTORS)]
    beats_office = sec[sec.office_minus_hi_bonf < 0].label.tolist()
    office_beats = sec[sec.office_minus_lo_bonf > 0].label.tolist()
    rank = singles.key.tolist().index("office") + 1
    first = sum(r2_score(y, runs["office"][s]) >= max(r2_score(y, runs[k][s]) for k in SECTORS)
                for s in range(M.N_SEEDS))
    b1, b2 = rank == 1, not beats_office
    verdict = ("Office jobs are the best single job type" if b1 and b2 else
               "Office jobs are among the best" if b2 else "Another sector is better")
    rows = [("B1", "office has the highest R2 of 21 single job types", f"rank {rank} of 21", b1),
            ("B2", "no sector clearly beats office (Bonferroni interval below 0)",
             f"clearly better than office: {beats_office or 'none'}; office clearly better than "
             f"{len(office_beats)} of 20", b2),
            ("seeds", "seeds where office ranks first (reported)", f"{first} of {M.N_SEEDS}", None)]
    return pd.DataFrame(rows, columns=["id", "criterion", "result", "pass"]), verdict, office_beats


def plot(res, path):
    """Bar chart of R2 for each single job type and the baseline, office highlighted."""
    d = res[res.key.isin(["office", "baseline", *SECTORS])].sort_values("R2")
    fig, ax = plt.subplots(figsize=(10, 7.5))
    shade = {"office": COLORS["blue"], "baseline": COLORS["muted"]}
    ax.barh(range(len(d)), d.R2, color=[shade.get(k, COLORS["grid"]) for k in d.key], height=0.7,
            zorder=2)
    names = {"office": "Office jobs (5 sectors)", "baseline": "No job feature"}
    ax.set_yticks(range(len(d)), [names.get(k, LABELS[k]) for k in d.key], fontsize=10,
                  color=COLORS["ink"])
    for k in names:
        ax.get_yticklabels()[d.key.tolist().index(k)].set_fontweight("bold")
    for i, v in enumerate(d.R2):
        ax.text(v + 0.004, i, f"{v:.2f}", va="center", fontsize=9, color=COLORS["ink"])
    ax.set_xlim(0, max(d.R2) + 0.06)
    ax.set_ylim(-0.6, len(d) - 0.4)
    ax.set_xlabel("Model fit, R² on held-out neighborhoods", fontweight="bold", color="black",
                  fontsize=12)
    ax.set_ylabel("Job type counted within a 10 minute drive", fontweight="bold", color="black",
                  fontsize=12)
    fig.suptitle("Bank, county and age plus one kind of nearby job", fontweight="bold",
                 color="black", fontsize=13, x=0.02, ha="left")
    ax.grid(axis="x", color=COLORS["grid"], lw=0.8, zorder=0)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    """Fit every model under spatial CV, then score and write Part A and Part B."""
    t, tracts, _, extra = M.load_inputs()
    y = t.log_dep.to_numpy()
    s10 = drive_sums(t, tracts, extra["roads"])
    x = M.design(t, M.bank_list(t))
    assert np.allclose(np.log1p(s10["office"]), x[OFFICE]), "sector sums do not reproduce office jobs"
    mats = designs(x, M.base_cols(x), s10)
    runs = {k: runs_for(M.ridge, xm, y, t) for k, xm in mats.items()}
    report(y, runs, runs_for(M.gbm, mats["office"], y, t), s10)


def report(y, runs, lgbm, s10):
    """Write the criteria, the sector table and the figure, and print a summary."""
    ac, _ = H.criteria(y, {"baseline": runs["baseline"], "office": runs["office"],
                           "LightGBM": lgbm}, "office")
    res = sector_table(y, runs, s10)
    b, verdict_b, office_beats = part_b(res, y, runs)
    verdict_a = H.verdict(ac)
    OUT.mkdir(parents=True, exist_ok=True)
    crit = pd.concat([ac.assign(part="A", verdict=verdict_a), b.assign(part="B", verdict=verdict_b)])
    crit.to_csv(OUT / "criteria.csv", index=False)
    res.sort_values("R2", ascending=False).to_csv(OUT / "sectors.csv", index=False,
                                                  float_format="%.4f")
    plot(res, OUT / "sectors.png")
    print(f"n={len(y)} seeds={M.N_SEEDS} boot={N_BOOT}")
    print(f"\nPart A: {verdict_a}\n{ac[['id', 'result', 'pass']].to_string(index=False)}")
    print(f"\nPart B: {verdict_b}\n{b[['id', 'result', 'pass']].to_string(index=False)}")
    print(f"office clearly better than: {office_beats}")
    cols = ["label", "R2", "gain", "gain_lo", "gain_hi", "office_minus", "office_minus_lo_bonf",
            "office_minus_hi_bonf", "spearman_with_office"]
    print(res.sort_values("R2", ascending=False)[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
