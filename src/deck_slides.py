"""Rebuild the deck's native charts, diagram and tables (slides 3, 5 and 8 to 13) from the committed results."""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

import deck_theme as T
import drive_time as DT
import fetch_data as FD
import h1_test as H
import model as M
import model_compare as MC
import office_only as OO
import office_sectors as O
import tuning

OUT = T.OUT
SIZE, DPI = (10.0, 5.625), 160
TITLE_PT, BODY_PT, LABEL_PT, NOTE_PT, BULLET_PT, LINE = 27.8, 14, 14, 12, 16, 37
FIRST_SOD_YEAR = 1994
MODEL_LABELS = {
    "Ridge": "Ridge", "Elastic Net": "Elastic Net", "Linear regression": "Linear regression", "Lasso": "Lasso",
    "Random Forest (tuned)": "Tuned random forest", "CatBoost (tuned)": "Tuned CatBoost",
    "XGBoost (tuned)": "Tuned XGBoost", "K-Nearest Neighbors": "K-nearest neighbors",
    "Baseline (bank + county + age, ridge)": "Baseline",
}
JOB_LABELS = {
    "office": "Office jobs", "baseline": "No job feature", "CNS01": "Agriculture", "CNS02": "Mining",
    "CNS03": "Utilities", "CNS04": "Construction", "CNS05": "Manufacturing", "CNS06": "Wholesale trade",
    "CNS07": "Retail trade", "CNS08": "Transportation", "CNS09": "Information", "CNS10": "Finance and insurance",
    "CNS11": "Real estate", "CNS12": "Professional services", "CNS13": "Management", "CNS14": "Admin and support",
    "CNS15": "Education", "CNS16": "Health care", "CNS17": "Arts and recreation", "CNS18": "Hotels and food",
    "CNS19": "Other services", "CNS20": "Public administration",
}


def shown(v, sign=False):
    """A value as the slides print it, with two decimals and a true minus sign."""
    return f"{v:{'+' if sign else ''}.2f}".replace("-", "−")


def slide3_rows():
    """Measures of success on slide 3, with the gain bar from h1_test and the sector count from office_sectors."""
    n = len(O.SECTORS)
    return pd.DataFrame([
        ("Accuracy gain", "Extra variation in deposits explained (R²)", f"At least {shown(H.MIN_R2_GAIN, True)}, "
                                                                        "interval above 0"),
        ("Second model", "LightGBM also gains from office jobs", "95% interval above 0"),
        ("Job type", f"Office jobs against the other {n} sectors", f"Highest R² of all {n + 1} job types"),
    ], columns=["Measure", "What it shows", "Office jobs pass if"])


def slide5_rows():
    """Data sources on slide 5, marking the ones this repository downloads."""
    return pd.DataFrame([
        (f"Branch deposits, {FIRST_SOD_YEAR} to {M.YEAR}", "FDIC", "Target, bank, branch age, competitors", True),
        ("CPB deposits, 2020 to 2026", "CPB", "CPB trends against predictions", False),
        ("ACS 5-year, 2019 to 2023", "Census", "Residents, income and homes nearby", False),
        (f"LODES workplace jobs, {FD.LODES_YEAR}", "Census", "Jobs near each branch or site", True),
        ("Credit union branches, 2026", "NCUA", "164 credit union competitors", False),
        ("Tract centers, Gazetteer", "Census", "Placing tracts and candidate sites", True),
        ("Hawaii road network", "OpenStreetMap", "Drive times", True),
    ], columns=["Dataset", "Source", "Used for", "In this repository"])


def slide8_numbers():
    """Rounds, test branches per round, neighborhood maps and the back-test behind slide 8."""
    n_branches = len(pd.read_csv(M.OUT / "branch_actual_vs_predicted.csv"))
    new = pd.read_csv(OO.OUT / "model_comparison.csv")["bt_n"].unique()
    if len(new) != 1:
        raise ValueError("models were back-tested on different branch counts")
    return {"rounds": M.N_FOLDS, "test_branches": round(n_branches / M.N_FOLDS), "maps": M.N_SEEDS,
            "backtest_year": MC.BACKTEST_YEAR, "new_branches": int(new[0])}


def slide9_rows():
    """Hyperparameters on slide 9, read from the model settings in model, model_compare and tuning."""
    alphas = M.ridge().named_steps["ridgecv"].alphas
    lasso, enet, knn = (MC.MODELS[k]().steps[-1][1] for k in ("Lasso", "Elastic Net", "K-Nearest Neighbors"))
    l1, ks = enet.l1_ratio, knn.param_grid["n_neighbors"]
    search = f"{tuning.N_ITER} random tries, {tuning.INNER_FOLDS} neighborhood folds"
    return pd.DataFrame([
        ("Ridge (chosen)", f"Penalty, {len(alphas)} values from {alphas.min():g} to {alphas.max():,.0f}",
         "Grid search, leave-one-out"),
        ("Lasso, Elastic Net", f"Penalty ({lasso.alphas} values), L1 share {min(l1):g} to {max(l1):g}",
         f"Grid search, {lasso.cv}-fold cross-validation"),
        ("Random forest", "Trees, depth, leaf size, features per split", search),
        ("XGBoost", "Trees, learning rate, depth, sampling, L1, L2", search),
        ("CatBoost", "Trees, learning rate, depth, L2, sampling", search),
        ("K-nearest neighbors", f"Neighbors: {', '.join(map(str, ks[:-1]))} or {ks[-1]}",
         f"Grid search, {knn.cv}-fold cross-validation"),
    ], columns=["Model", "Hyperparameters tuned", "How the best setting was chosen"])


def slide10_rows():
    """Each model's R² on unseen areas and on new branches, best first, from office_only.py."""
    res = pd.read_csv(OO.OUT / "model_comparison.csv")
    rows = pd.DataFrame({"model": res["model"].map(MODEL_LABELS), "unseen": res["r2"], "new": res["bt_r2"],
                         "linear": res["model"].isin(MC.LINEAR)})
    if rows["model"].isna().any():
        raise ValueError("model_comparison.csv has a model with no slide label")
    return rows.sort_values("unseen", ascending=False, ignore_index=True)


def slide11_numbers():
    """Baseline and office model R², the gain and the LightGBM check, from model.py and office_sectors.py."""
    s = pd.read_csv(M.OUT / "model_summary.csv", index_col=0)["value"]
    base, office = float(s["R2_baseline"]), float(s["R2_model"])
    checks = pd.read_csv(O.OUT / "criteria.csv").set_index("id")["pass"]
    return {"baseline": base, "office": office, "gain": office - base, "min_gain": H.MIN_R2_GAIN,
            "lightgbm_agrees": checks["AC5"] in (True, "True")}


def slide12_rows():
    """Office jobs R² for each drive time with the 10 minute R² plus the Bonferroni interval of the gap to it."""
    res = pd.read_csv(DT.OUT / "radii.csv").set_index("key")
    office = res[res["job"] == "office"]
    ref = office.loc[office["minutes"] == DT.REF, "R2"].iloc[0]
    rows = pd.DataFrame({"minutes": office["minutes"].astype(int), "r2": office["R2"],
                         "lo": ref + office["lo_bonf"], "hi": ref + office["hi_bonf"],
                         "best": office["seeds_best"] > 0}).reset_index(drop=True)
    return rows, float(res.loc["baseline", "R2"])


def slide13_rows():
    """The 21 job types and the baseline with 95% intervals, tied with office jobs (A to Z) or clearly below."""
    res = pd.read_csv(O.OUT / "sectors.csv")
    res = res[res["key"].isin(JOB_LABELS)]
    if (res["office_minus_hi95"] < 0).any():
        raise ValueError("a job type is clearly above office jobs, which slide 13 has no column for")
    base = res.loc[res["key"] == "baseline", "R2"].iloc[0]
    rows = pd.DataFrame({"job": res["key"].map(JOB_LABELS), "r2": res["R2"], "lo": base + res["gain_lo"],
                         "hi": base + res["gain_hi"], "baseline": res["key"] == "baseline",
                         "tied": (res["key"] == "office") | (res["office_minus_lo95"] <= 0)})
    tied = rows[rows["tied"]].sort_values("job")
    below = rows[~rows["tied"]].sort_values("r2", ascending=False)
    return pd.concat([tied, below], ignore_index=True)


def new_slide(title):
    """A 16:9 figure on the deck background with the slide title, drawn in slide pixels (1600 by 900)."""
    fig = plt.figure(figsize=SIZE, dpi=DPI, facecolor=T.BG)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1600)
    ax.set_ylim(900, 0)
    ax.axis("off")
    ax.text(70, 152, title, fontsize=TITLE_PT, family=T.font_or_fallback(T.TITLE_FONT), color=T.TEXT)
    return fig, ax


def save(fig, name):
    """Write a slide figure into results/deck and close it."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=DPI, facecolor=T.BG, transparent=False)
    plt.close(fig)
    return OUT / name


def say(ax, xy, text, size=BODY_PT, color=T.TEXT, **kw):
    """Text at a point in slide pixels, vertically centered."""
    return ax.text(*xy, text, fontsize=size, color=color, va="center", **kw)


def lead(ax, xy, word, text):
    """A gold lead word followed by plain text, with any further lines below."""
    first, *rest = text.split("\n")
    w = say(ax, xy, word, color=T.GOLD)
    ax.annotate(" " + first, (1, 0.5), xycoords=w, va="center", fontsize=BODY_PT, color=T.TEXT)
    for k, line in enumerate(rest, 1):
        say(ax, (xy[0], xy[1] + LINE * k), line)


def bullets(ax, items, gap=43):
    """Right-hand bullet list, each item given as its first line's height and its text."""
    for y, text in items:
        ax.plot([1156], [y], "o", ms=4.5, color=T.TEXT)
        for k, line in enumerate(text.split("\n")):
            say(ax, (1208, y + k * gap), line, BULLET_PT)


def slide3():
    """Write the slide 3 table."""
    return save_table(slide3_rows(), "slide03_measures.csv")


def slide5():
    """Write the slide 5 table."""
    return save_table(slide5_rows(), "slide05_sources.csv")


def slide9():
    """Write the slide 9 table."""
    return save_table(slide9_rows(), "slide09_models.csv")


def save_table(rows, name):
    """Write table rows as CSV into results/deck."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows.to_csv(OUT / name, index=False)
    return OUT / name, rows


def slide8():
    """Train, validation and test rounds: test and validation cells moving one place each round."""
    n = slide8_numbers()
    fig, ax = new_slide("Train, Validation and Test Sets")
    color = {"Test": T.GOLD, "Val": T.TERRA_L, None: T.TEAL_L}
    for r, y in zip((1, 2, 3, None, n["rounds"]), (259, 328, 398, 474, 552)):
        if r is None:
            for x in (163, 655):
                ax.plot([x] * 3, [y - 9, y, y + 9], "o", ms=2.6, color=T.GOLD)
            continue
        say(ax, (241, y), f"Round {r}", ha="right")
        for k in range(n["rounds"]):
            kind = {r - 1: "Test", r % n["rounds"]: "Val"}.get(k)
            ax.add_patch(Rectangle((260 + 100 * k, y - 30), 90, 60, color=color[kind]))
            if kind:
                say(ax, (305 + 100 * k, y), kind, color=T.BG if kind == "Test" else T.TEXT, ha="center")
    for y, kind, word, text in ((267, None, "Train:", "the model learns\nfrom these branches"),
                                (403, "Val", "Validation:", "held-back\ntraining branches pick the\nmodel's settings"),
                                (539, "Test", "Test:", f"about {n['test_branches']} branches\n"
                                                       "the model has never seen")):
        ax.add_patch(Rectangle((1096, y - 19), 38, 38, color=color[kind]))
        lead(ax, (1160, y), word, text)
    say(ax, (88, 635), f"Every branch is tested once. The whole process repeats on {n['maps']} different")
    say(ax, (88, 671), "neighborhood maps.")
    lead(ax, (88, 746), "Final check:", f"train on the branches opened before {n['backtest_year']}, then test on the "
                                      f"{n['new_branches']} opened since.")
    return save(fig, "slide08_train_validation_test.png"), n


def slide10():
    """Model bars on unseen areas, linear models in gold, with each model's R² on new branches beside them."""
    rows = slide10_rows()
    fig, ax = new_slide("Linear models tie for best, all weak on new branches")
    x0, scale = 455, 657
    say(ax, (472, 259), "Unseen areas", LABEL_PT)
    say(ax, (968, 259), "New branches", LABEL_PT, ha="center")
    ax.plot([x0, x0], [287, 835], color=T.AXIS, lw=1.2)
    for i, r in rows.iterrows():
        y, end = 319 + 60.9 * i, x0 + r["unseen"] * scale
        ax.add_patch(Rectangle((x0 + 1, y - 22), end - x0 - 1, 44, color=T.GOLD if r["linear"] else T.TERRA))
        say(ax, (end - 14, y), shown(r["unseen"]), LABEL_PT, T.BG, ha="right")
        say(ax, (428, y), r["model"], LABEL_PT, ha="right")
        say(ax, (968, y), shown(r["new"]), LABEL_PT, T.TERRA_L, ha="center")
    say(ax, (75, 545), "Model", LABEL_PT, rotation=90, ha="center")
    bullets(ax, [(415, "Linear models tie\nfor best"), (532, "Trees and KNN trail"),
                 (606, "All weak on new\nbranches")])
    return save(fig, "slide10_models.png"), rows


def slide11():
    """Two bars: bank, county and age against the same plus office jobs."""
    n = slide11_numbers()
    fig, ax = new_slide(f"Office jobs lift R² from {shown(n['baseline'])} to {shown(n['office'])}")
    x0, scale = 486, 1085
    ax.plot([x0, x0], [237, 760], color=T.AXIS, lw=1.2)
    for y, label, v, c in ((358, "Bank, county and age", n["baseline"], T.TERRA),
                           (638, "Plus office jobs", n["office"], T.GOLD)):
        ax.add_patch(Rectangle((x0 + 1, y - 87), v * scale - 1, 174, color=c))
        say(ax, (x0 + v * scale - 16, y), shown(v), 18, T.BG, ha="right")
        say(ax, (463, y), label, LABEL_PT + 1.5, ha="right")
    say(ax, (758, 812), "R² (variation explained)", LABEL_PT, ha="center")
    say(ax, (65, 498), "Model", LABEL_PT, rotation=90, ha="center")
    agree = "LightGBM agrees" if n["lightgbm_agrees"] else "LightGBM does not agree"
    bullets(ax, [(383, "Half the variation\nexplained"),
                 (499, f"Gain {shown(n['gain'], True)}, well\nabove the {shown(n['min_gain'], True)} bar"),
                 (616, agree)])
    return save(fig, "slide11_office_lift.png"), n


def slide12():
    """Office jobs R² by drive time, the best-fitting times in gold, with the 10 minute level and the baseline."""
    rows, base = slide12_rows()
    fig, ax = new_slide("A 5 to 10 minute drive fits best")

    def y(v):
        return 703 - v * 884

    ref = rows.loc[rows["minutes"] == DT.REF, "r2"].iloc[0]
    ax.plot([208, 1328], [y(ref)] * 2, color=T.GOLD, lw=1.2, ls=(0, (1, 4)))
    ax.plot([208, 1328], [y(base)] * 2, color=T.AXIS, lw=1.6, ls=(0, (5, 4)), zorder=3)
    say(ax, (1352, y(ref)), f"{DT.REF} min level", NOTE_PT, T.GOLD)
    say(ax, (1352, y(base)), f"Baseline {shown(base)}", NOTE_PT, T.AXIS)
    for i, r in rows.iterrows():
        x = 301 + 186.8 * i
        ax.add_patch(Rectangle((x - 57.5, y(r["r2"])), 115, 703 - y(r["r2"]), color=T.GOLD if r["best"] else T.TERRA))
        say(ax, (x, 666), shown(r["r2"]), LABEL_PT, T.BG, ha="center")
        say(ax, (x, 745), f"{r['minutes']} min", LABEL_PT, ha="center")
        if r["hi"] - r["lo"] > 1e-9:
            ax.plot([x, x], [y(r["lo"]), y(r["hi"])], color=T.TEXT, lw=1.6, zorder=4)
            for v in (r["lo"], r["hi"]):
                ax.plot([x - 11, x + 11], [y(v)] * 2, color=T.TEXT, lw=1.6, zorder=4)
    ax.plot([208, 1328], [703, 703], color=T.AXIS, lw=1.2)
    say(ax, (133, 455), "R² (variation explained)", LABEL_PT, rotation=90, ha="center")
    return save(fig, "slide12_drive_time.png"), rows


def slide13():
    """Job types tied with office jobs on the left (A to Z) and clearly below on the right (by R²), with intervals."""
    rows = slide13_rows()
    fig, ax = new_slide("Most job types predict deposits about equally well")
    scale = 458
    columns = ((491, 460, "Tied with office jobs", T.GOLD), (1187, 1164, "Clearly below office jobs", T.TEXT))
    for (x0, xh, head, color), part in zip(columns, (rows[rows["tied"]], rows[~rows["tied"]])):
        say(ax, (xh, 227), head, LABEL_PT, color, ha="center")
        ax.plot([x0, x0], [250, 712], color=T.AXIS, lw=1.2)
        for i, (_, r) in enumerate(part.iterrows()):
            y = 268 + 38.4 * i
            fill = T.TERRA if r["baseline"] else T.GOLD if r["tied"] else T.TEAL_L
            ax.add_patch(Rectangle((x0 + 1, y - 15), r["r2"] * scale, 30, color=fill))
            say(ax, (x0 + 17, y), shown(r["r2"]), LABEL_PT - 1.5, T.TEXT if fill == T.TEAL_L else T.BG)
            say(ax, (x0 - 27, y), r["job"], LABEL_PT, ha="right")
            if r["hi"] - r["lo"] > 1e-9:
                ax.plot([x0 + r["lo"] * scale, x0 + r["hi"] * scale], [y, y], color=T.TEXT, lw=1.6, zorder=3)
    say(ax, (829, 748), "R² (variation explained)", LABEL_PT, ha="center")
    say(ax, (83, 478), "Kind of nearby job", LABEL_PT, rotation=90, ha="center")
    say(ax, (88, 798), "Lines show 95% intervals.", NOTE_PT)
    return save(fig, "slide13_job_types.png"), rows


def main():
    """Write every rebuilt slide figure and table and print what each shows."""
    T.use_fonts()
    for make in (slide3, slide5, slide8, slide9, slide10, slide11, slide12, slide13):
        path, values = make()
        print(f"\n{path.name}\n{values.to_string(index=False) if isinstance(values, pd.DataFrame) else values}")


if __name__ == "__main__":
    main()
