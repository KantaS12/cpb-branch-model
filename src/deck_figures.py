"""Small figures for the preprocessing and settings search steps of the office jobs model."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import osmium
import pandas as pd
import shapefile
from matplotlib import patheffects
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator
from scipy.stats import skew
from sklearn.preprocessing import StandardScaler

import features as F
import model as M
import tuning as T
from roads import PBF

matplotlib.use("Agg")

OUT = M.OUT / "deck_figures"
SHAPES = F.RAW / "census" / "cb_2023_15_tract_500k.shp"
BLUE, GRAY, AXIS, INK = "#2a78d6", "#59636e", "#8c959f", "#1f2328"
GRID, LAND, LIGHT, WHITE = "#d8dee4", "#eef1f4", "#c9d1d9", "#ffffff"
SMALL, WIDE, DPI = (3.0, 2.3), (4.4, 3.2), 300
TITLE_PT = 10.5
KM_DEG = 6371.0 * np.pi / 180
BAND_EDGES = (5, 10, 15)
BAND_LABELS = ("5 or less", "5 to 10", "10 to 15", "Over 15")
BAND_COLORS = (BLUE, "#7eaee8", "#c3d9f4", LAND)
DRIVE_BOX = (-14.0, 14.0, -5.2, 14.0)
OFFICE_EDGES = (100, 500, 2000)
OFFICE_LABELS = ("Under 100", "100 to 500", "500 to 2,000", "Over 2,000")
OFFICE_COLORS = BAND_COLORS[::-1]
MAJOR_ROADS = {"motorway", "trunk", "primary", "secondary"}
SEARCH_MODEL = "XGBoost"
SEARCH_AXES = ("max_depth", "min_child_weight")
HALO = [patheffects.withStroke(linewidth=2, foreground=WHITE)]

plt.rcParams.update({
    "font.family": "Nimbus Sans", "font.size": 8, "text.color": INK,
    "axes.labelsize": 8.5, "axes.labelweight": "bold", "axes.labelcolor": INK, "axes.labelpad": 3,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.facecolor": WHITE, "figure.facecolor": WHITE,
    "savefig.facecolor": WHITE, "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.color": INK,
    "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0,
    "ytick.minor.size": 0, "xtick.major.pad": 2.5, "ytick.major.pad": 2.5, "legend.fontsize": 8,
    "legend.frameon": False, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2,
})


def new_fig(size, title, **kw):
    """Constrained-layout figure with a bold left-aligned chart title."""
    fig = plt.figure(figsize=size, layout="constrained", **kw)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, hspace=0, wspace=0.04)
    fig.suptitle(title, x=0.02, ha="left", fontsize=TITLE_PT, fontweight="bold", color=INK)
    return fig


def save(fig, name, out=None):
    """Write the figure at its slide size and close it."""
    out = out or OUT
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=DPI)
    plt.close(fig)
    return out / name


def value_grid(ax, axis):
    """Light gridlines on the value axis only, drawn under the data."""
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def thousands(v, _=None):
    """Tick label with a thousands separator."""
    return f"{v:,.0f}"


def filter_steps(b):
    """Offices removed by each training filter in features.load_branches, checked against train_ok."""
    head = b["BKMO"] != 0
    full = b["BRSERTYP"] == 11
    steps = pd.Series({
        "Main offices": head.sum(),
        "In-store": (~head & (b["BRSERTYP"] == 12)).sum(),
        "Limited service": (~head & ~b["BRSERTYP"].isin([11, 12])).sum(),
        "Zero deposits": (~head & full & ~(b["deposits"] > 0)).sum(),
    })
    if len(b) - steps.sum() != b["train_ok"].sum():
        raise ValueError("filter steps do not add up to the training rows")
    return steps


def drive_band(minutes):
    """Band index 0 to 3 for drive minutes: 5 or less, 5 to 10, 10 to 15, over 15."""
    return np.digitize(minutes, BAND_EDGES, right=True)


def to_km(lon, lat, origin):
    """Planar km east and north of an origin (lat, lon)."""
    lat0, lon0 = origin
    return (np.asarray(lon) - lon0) * KM_DEG * np.cos(np.radians(lat0)), (np.asarray(lat) - lat0) * KM_DEG


def tract_rings():
    """Census tract outlines as lists of (lon, lat) rings keyed by GEOID."""
    out = {}
    for rec in shapefile.Reader(str(SHAPES)).iterShapeRecords():
        pts = np.asarray(rec.shape.points)
        parts = list(rec.shape.parts) + [len(pts)]
        out[rec.record["GEOID"]] = [pts[a:b] for a, b in zip(parts[:-1], parts[1:])]
    return out


def major_roads(origin, box):
    """Major road polylines in km around an origin, from the OpenStreetMap extract."""
    x0, x1, y0, y1 = box
    lines = []
    for obj in osmium.FileProcessor(str(PBF), osmium.osm.NODE | osmium.osm.WAY).with_locations():
        if obj.is_way() and obj.tags.get("highway") in MAJOR_ROADS:
            pts = np.array([(n.lon, n.lat) for n in obj.nodes if n.location.valid()]).reshape(-1, 2)
            x, y = to_km(pts[:, 0], pts[:, 1], origin)
            if ((x > x0) & (x < x1) & (y > y0) & (y < y1)).any():
                lines.append(np.c_[x, y])
    return lines


def tract_patches(rings, geoids, origin):
    """One compound path patch per tract, in km around the origin, holes kept."""
    patches = []
    for g in geoids:
        verts = [np.c_[to_km(r[:, 0], r[:, 1], origin)] for r in rings[g]]
        patches.append(PathPatch(Path.make_compound_path(*[Path(v, closed=True) for v in verts])))
    return patches


def map_axes(ax, box, step):
    """Equal-scale km axes with a thin frame and sparse ticks."""
    x0, x1, y0, y1 = box
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(AXIS)
        s.set_linewidth(0.6)
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_locator(MultipleLocator(step))
    fmt = FuncFormatter(lambda v, _: f"{v:.0f}".replace("-", "−"))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel("Kilometers east")
    ax.set_ylabel("Kilometers north")


def mark_mccully(ax, side=-1):
    """Star and label for CPB McCully at the map origin, the label below left (-1) or right (1)."""
    ax.scatter([0], [0], marker="*", s=70, color=INK, ec=WHITE, lw=0.6, zorder=4)
    ax.annotate("CPB McCully", (0, 0), xytext=(5 * side, -7), textcoords="offset points",
                ha="left" if side > 0 else "right", va="center", weight="bold", path_effects=HALO, zorder=5)


def map_legend(ax, colors, labels, title):
    """Framed class legend in the map's upper right corner."""
    handles = [Patch(fc=c, ec=AXIS if c == LAND else c, lw=0.4) for c in colors]
    leg = ax.legend(handles, labels, title=title, title_fontproperties={"weight": "bold", "size": 8},
                    loc="upper right", handlelength=1.0, borderpad=0.4, labelspacing=0.25, alignment="left",
                    frameon=True, facecolor=WHITE, edgecolor=AXIS, framealpha=1, fancybox=False)
    leg.get_frame().set_linewidth(0.5)


def fig_filter(b):
    """Waterfall from all FDIC offices to the full-service branches kept for training."""
    steps = filter_steps(b)
    fig = new_fig(SMALL, f"{b['train_ok'].sum()} of {len(b)} offices kept")
    ax = fig.add_subplot()
    labels = ["All offices", *steps.index, "Kept"]
    yy = np.arange(len(labels))[::-1]
    ax.barh(yy[0], len(b), color=LIGHT, height=0.62)
    ax.annotate(f"{len(b)}", (len(b), yy[0]), xytext=(3, 0), textcoords="offset points",
                va="center")
    left = len(b)
    for yi, n in zip(yy[1:-1], steps):
        ax.barh(yi, -n, left=left, color=GRAY, height=0.62)
        ax.annotate(f"−{n}" if n else "0", (left, yi), xytext=(3, 0), textcoords="offset points",
                    va="center")
        left -= n
    ax.barh(yy[-1], left, color=BLUE, height=0.62)
    ax.annotate(f"{left}", (left, yy[-1]), xytext=(3, 0), textcoords="offset points", va="center",
                weight="bold")
    ax.set_yticks(yy, labels)
    ax.set_xlim(0, 252)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.xaxis.set_major_locator(FixedLocator([0, 50, 100, 150, 200]))
    ax.set_xlabel("Bank offices, June 2026")
    ax.set_ylabel("Filter step")
    ax.spines["left"].set_visible(False)
    value_grid(ax, "x")
    return save(fig, "pp1_filter.png")


def fig_log(t):
    """Branch deposits as raw dollars and on a log scale, sharing the count axis."""
    dep = t["deposits"] / 1e3
    fig = new_fig(SMALL, "Log scale tames the biggest branches")
    raw, log = fig.subplots(1, 2, sharey=True)
    raw.hist(dep, bins=np.arange(0, 1201, 50), color=GRAY, ec=WHITE, lw=0.4)
    log.hist(dep, bins=np.logspace(np.log10(5), np.log10(1500), 19), color=BLUE, ec=WHITE, lw=0.4)
    log.set_xscale("log")
    log.xaxis.set_major_locator(FixedLocator([10, 100, 1000]))
    log.xaxis.set_minor_locator(NullLocator())
    for ax in (raw, log):
        ax.xaxis.set_major_formatter(FuncFormatter(thousands))
        value_grid(ax, "y")
    raw.xaxis.set_major_locator(FixedLocator([0, 500, 1000]))
    raw.set_xlim(0, 1200)
    raw.set_xlabel("Deposits ($M)")
    log.set_xlabel("Deposits ($M, log)")
    raw.set_ylabel("Branches")
    log.tick_params(axis="y", labelleft=False)
    return save(fig, "pp2_log.png")


def fig_office(tracts, rings, mc):
    """Office jobs per tract (LODES, 5 office sectors) around CPB McCully, in classes."""
    origin = (mc["lat"], mc["lon"])
    fig = new_fig(SMALL, "Office jobs per census tract")
    ax = fig.add_subplot()
    level = pd.Series(np.digitize(tracts["jobs_office"], OFFICE_EDGES), index=tracts["GEOID"])
    geoids = [g for g in rings if g in level.index and g[2:5] == "003"]
    ax.add_collection(PatchCollection(tract_patches(rings, geoids, origin), lw=0.3, ec=WHITE,
                                      fc=[OFFICE_COLORS[level[g]] for g in geoids]))
    mark_mccully(ax, side=1)
    map_axes(ax, DRIVE_BOX, 5)
    map_legend(ax, OFFICE_COLORS, OFFICE_LABELS, "Office jobs")
    return save(fig, "pp3_office.png")


def fig_drive(tracts, rings, mc, minutes):
    """Tracts around CPB McCully shaded by drive minutes on the road network."""
    origin = (mc["lat"], mc["lon"])
    fig = new_fig(SMALL, "Drive minutes from CPB McCully")
    ax = fig.add_subplot()
    band = pd.Series(drive_band(minutes), index=tracts["GEOID"])
    geoids = [g for g in rings if g in band.index and g[2:5] == "003"]
    ax.add_collection(PatchCollection(tract_patches(rings, geoids, origin), lw=0.3, ec=WHITE,
                                      fc=[BAND_COLORS[band[g]] for g in geoids]))
    ax.add_collection(LineCollection(major_roads(origin, DRIVE_BOX), color=INK, lw=0.3,
                                     alpha=0.4))
    mark_mccully(ax)
    map_axes(ax, DRIVE_BOX, 5)
    map_legend(ax, BAND_COLORS, BAND_LABELS, "Minutes")
    return save(fig, "pp4_drive.png")


def fig_scale(x):
    """Two inputs on their own units, then after standardizing to mean 0 and SD 1."""
    cols = {M.OFFICE: "Office jobs,\n10 min (log)", "age_yrs": "Branch\nage (years)"}
    raw = x[list(cols)]
    z = StandardScaler().fit_transform(raw)
    rng = np.random.default_rng(0)
    jit = rng.uniform(-0.17, 0.17, raw.shape)
    fig = new_fig(SMALL, "Inputs put on one shared scale")
    before, after = fig.subplots(1, 2, sharey=True)
    for i in range(len(cols)):
        before.scatter(raw.iloc[:, i], i + jit[:, i], s=3, color=GRAY, alpha=0.6, lw=0)
        after.scatter(z[:, i], i + jit[:, i], s=3, color=BLUE, alpha=0.6, lw=0)
    before.set_yticks(range(len(cols)), list(cols.values()))
    before.set_ylim(-0.55, len(cols) - 0.45)
    before.invert_yaxis()
    before.xaxis.set_major_locator(FixedLocator([0, 50, 100]))
    before.set_xlim(-5, raw.to_numpy().max() * 1.05)
    after.xaxis.set_major_locator(FixedLocator([-2, 0, 2]))
    after.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}".replace("-", "−")))
    after.set_xlim(-3.6, 3.6)
    after.tick_params(axis="y", labelleft=False)
    before.set_xlabel("Raw value")
    after.set_xlabel("Standardized (SD)")
    before.set_ylabel("Input")
    for ax in (before, after):
        ax.spines["left"].set_visible(False)
        value_grid(ax, "x")
    return save(fig, "pp5_scale.png")


def ridge_curves(x, y, splits):
    """Leave-one-out R2 for each ridge penalty, fit on the training part of each outer round."""
    rows = []
    for k, (tr, _) in enumerate(splits, 1):
        pipe = M.ridge().set_params(ridgecv__store_cv_results=True).fit(x.iloc[tr], y[tr])
        r = pipe.named_steps["ridgecv"]
        r2 = 1 - r.cv_results_.mean(0) / y[tr].var()
        rows += [{"round": k, "alpha": a, "r2": v, "chosen": a == r.alpha_} for a, v in zip(r.alphas, r2)]
    return pd.DataFrame(rows)


def fig_ridge(curves):
    """Validation score against the ridge penalty, one line per outer round, best marked."""
    fig = new_fig(WIDE, "Ridge: 30 penalties tried, best kept each round")
    ax = fig.add_subplot()
    for _, c in curves.groupby("round"):
        ax.plot(c["alpha"], c["r2"], color=GRAY, lw=0.8, alpha=0.75)
    best = curves[curves["chosen"]]
    ax.scatter(best["alpha"], best["r2"], s=26, color=BLUE, ec=WHITE, lw=0.7, zorder=3)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100, 1000]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}" if v < 1 else thousands(v)))
    ax.set_xlabel("Penalty strength (log scale)")
    ax.set_ylabel("Validation R2 (leave one out)")
    value_grid(ax, "y")
    handles = [Line2D([], [], color=GRAY, lw=0.8), Line2D([], [], marker="o", ls="", ms=5, color=BLUE,
                                                          mec=WHITE)]
    ax.legend(handles, [f"One of {curves['round'].nunique()} CV rounds", "Penalty kept"],
              loc="lower left", handlelength=1.4)
    return save(fig, "ms1_ridge.png")


def random_search(x, y, latlon, tr):
    """Rerun the tuned tree search on one outer round and return every try with its inner R2."""
    s = T.SpatialSearch(SEARCH_MODEL, latlon, [])
    s.fit(x.iloc[tr], y[tr])
    res = pd.DataFrame(s.search_.cv_results_)
    keep = [c for c in res if c.startswith("param_")]
    out = res[keep].rename(columns=lambda c: c.removeprefix("param_")).astype(float)
    return out.assign(r2=res["mean_test_score"], best=res["rank_test_score"] == 1)


def spread(res, col, by, step=0.17):
    """Side-by-side offsets for tries that share the same pair of grid values, worst first."""
    rank = res.sort_values("r2").groupby(by).cumcount()
    size = res.groupby(by)[col].transform("size")
    return res[col] + (rank.reindex(res.index) - (size - 1) / 2) * step


def fig_random(res):
    """The random tries on tree depth and minimum leaf size, colored by inner R2, best ringed."""
    xa, ya = SEARCH_AXES
    fig = new_fig(WIDE, f"{SEARCH_MODEL}: {len(res)} random settings tried, best kept")
    ax = fig.add_subplot()
    cmap = LinearSegmentedColormap.from_list("score", [LIGHT, BLUE, "#123f78"])
    res = res.assign(px=spread(res, xa, [xa, ya])).sort_values("r2")
    sc = ax.scatter(res["px"], res[ya], c=res["r2"], cmap=cmap, vmin=0, vmax=res["r2"].max(), s=36,
                    ec=WHITE, lw=0.6, zorder=3)
    b = res[res["best"]].iloc[0]
    ax.scatter([b["px"]], [b[ya]], s=130, fc="none", ec=INK, lw=1.2, zorder=4)
    ax.annotate(f"Kept, R2 {b['r2']:.2f}", (b["px"], b[ya]), xytext=(10, 8), textcoords="offset points",
                weight="bold", path_effects=HALO, zorder=5)
    ax.set_xticks(range(1, 7))
    ax.set_xlim(0.45, 6.55)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(0.75, 27)
    ax.set_xlabel("Max tree depth")
    ax.set_ylabel("Min branches per leaf")
    value_grid(ax, "y")
    extend = "min" if res["r2"].min() < 0 else "neither"
    cb = fig.colorbar(sc, ax=ax, shrink=0.85, aspect=22, pad=0.02, extend=extend, extendfrac=0.04)
    cb.set_label("Validation R2", weight="bold", color=INK)
    cb.set_ticks(np.arange(0, res["r2"].max() + 1e-9, 0.1))
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    return save(fig, "ms2_random.png")


def collect():
    """Everything the figures need, from the same inputs and office model design as model.main."""
    t, tracts, br, extra = M.load_inputs()
    x = M.design(t, M.bank_list(t))
    y = t["log_dep"].to_numpy()
    xm = x[M.base_cols(x) + [M.OFFICE]]
    latlon = t[["lat", "lon"]]
    splits = M.spatial_folds(latlon, 0)
    mc = br[br["ADDRESBR"].str.contains(M.MCCULLY_ADDR, na=False)].iloc[0]
    minutes = extra["roads"].minutes(pd.DataFrame([mc[["lat", "lon"]]]), tracts)[0]
    return {"branches": br, "t": t, "tracts": tracts, "x": x, "mc": mc, "minutes": minutes,
            "curves": ridge_curves(xm, y, splits), "search": random_search(xm, y, latlon, splits[0][0])}


def draw(d):
    """Write all seven figures and return the key numbers for captions."""
    rings = tract_rings()
    fig_filter(d["branches"])
    fig_log(d["t"])
    fig_office(d["tracts"], rings, d["mc"])
    fig_drive(d["tracts"], rings, d["mc"], d["minutes"])
    fig_scale(d["x"])
    fig_ridge(d["curves"])
    fig_random(d["search"])
    dep = d["t"]["deposits"]
    best = d["curves"][d["curves"]["chosen"]]
    s = d["search"]
    return {**filter_steps(d["branches"]).to_dict(), "kept": int(d["branches"]["train_ok"].sum()),
            "office_jobs_statewide": int(d["tracts"]["jobs_office"].sum()),
            "skew_raw": skew(dep), "skew_log": skew(np.log(dep)),
            "ridge_alphas": ", ".join(f"{a:.3g}" for a in best["alpha"]),
            "search_best_r2": s["r2"].max(), "search_worst_r2": s["r2"].min(),
            "search_best": s[s["best"]].iloc[0].drop(["r2", "best"]).to_dict()}


def main():
    """Build the figures and print the caption numbers."""
    for k, v in draw(collect()).items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
