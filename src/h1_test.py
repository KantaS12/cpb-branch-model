"""H1 acceptance criteria (location features improve deposit prediction) and the verdict rule."""
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import model as M

N_BOOT = 2000
MIN_R2_GAIN = 0.05


def boot_gain(y, p, p0, metric):
    """Point gain of p over p0 and its 95% bootstrap interval."""
    rng = np.random.default_rng(0)
    g = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        g.append(metric(y[i], p[i]) - metric(y[i], p0[i]))
    return metric(y, p) - metric(y, p0), *np.percentile(g, [2.5, 97.5])


def criteria(y, runs, primary="ridge"):
    """Evaluate AC1 to AC5 for runs keyed baseline, primary and LightGBM."""
    avg = {k: np.mean(v, 0) for k, v in runs.items()}
    models = [primary, "LightGBM"]
    gains = pd.DataFrame([
        (m, name, *boot_gain(y, avg[m], avg["baseline"], fn))
        for m in models for name, fn in [("R2", r2_score), ("pairwise", M.pairwise_accuracy)]
    ], columns=["model", "metric", "gain", "ci_low", "ci_high"]).set_index(["model", "metric"])
    seed_pos = {m: sum(r2_score(y, a) > r2_score(y, b) for a, b in zip(runs[m], runs["baseline"]))
                for m in models}
    r2, pw, pw_l = gains.loc[(primary, "R2")], gains.loc[(primary, "pairwise")], \
        gains.loc[("LightGBM", "pairwise")]
    rows = [
        ("AC1", "R2 gain 95% interval above 0", f"{r2.gain:+.3f} ({r2.ci_low:+.3f} to {r2.ci_high:+.3f})",
         r2.ci_low > 0),
        ("AC2", f"R2 gain at least {MIN_R2_GAIN}", f"{r2.gain:+.3f}", r2.gain >= MIN_R2_GAIN),
        ("AC3", "pairwise ranking gain 95% interval above 0",
         f"{pw.gain:+.3f} ({pw.ci_low:+.3f} to {pw.ci_high:+.3f})", pw.ci_low > 0),
        ("AC4", f"R2 gain positive in all {M.N_SEEDS} seeds ({primary})",
         f"{primary} {seed_pos[primary]} of {M.N_SEEDS}, "
         f"LightGBM {seed_pos['LightGBM']} of {M.N_SEEDS}",
         seed_pos[primary] == M.N_SEEDS),
        ("AC5", "AC3 also passes with LightGBM",
         f"{pw_l.gain:+.3f} ({pw_l.ci_low:+.3f} to {pw_l.ci_high:+.3f})", pw_l.ci_low > 0),
    ]
    return pd.DataFrame(rows, columns=["id", "criterion", "result", "pass"]), gains


def verdict(ac):
    """Apply the verdict rule to the criteria table."""
    p = ac.set_index("id")["pass"]
    if p.all():
        return "Accept H1"
    if p["AC3"] and p["AC5"]:
        return "Partly supported"
    if not p["AC2"] and not p["AC3"]:
        return "Reject H1"
    return "Inconclusive"
