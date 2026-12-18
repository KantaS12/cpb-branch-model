"""Dark-theme figures for the final deck: the test sets on 5 neighborhood maps, model sketches and slide 6 charts."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path
from matplotlib.ticker import FixedLocator, FuncFormatter
from shapely.geometry import Polygon
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor

import deck_figures as D
import deck_theme as T
import model as M

OUT = T.OUT
DPI = 300
OAHU_BOX = (-48.5, 20.5, -6.0, 48.0)
ISLANDS_BOX = (-215.0, 320.0, -275.0, 110.0)
FIG_IN = (9.2, 4.2432)
STYLES = {"big": (0.9, 9, True), "inset": (0.3, 7, False), "thumb": (0.4, 0, False)}
ROUND = ("#E2C07C", "#C8876B", "#4FA3A5", "#9DBA78", "#9C93D1", "#D68FA8", "#EDE3C8", "#74A9D8")
LAND, BORDER = "#24525C", T.BG


def load():
    """Training table, tracts, branches, design matrix and McCully's row."""
    t, tracts, br, _ = M.load_inputs()
    mc = br[br["ADDRESBR"].str.contains(M.MCCULLY_ADDR, na=False)].iloc[0]
    return {"t": t, "tracts": tracts, "br": br, "x": M.design(t, M.bank_list(t)), "mc": mc}


def mccully_index(t):
    """Row of CPB McCully in the training table."""
    return int(np.flatnonzero(t["ADDRESBR"].str.contains(M.MCCULLY_ADDR, na=False).to_numpy())[0])


def test_sets(t, seed):
    """Neighborhood model and the test set (1 to 8) of each neighborhood, as model.spatial_folds builds them."""
    latlon = t[["lat", "lon"]]
    km = KMeans(M.N_AREAS, n_init=10, random_state=seed).fit(latlon)
    if not np.array_equal(km.labels_, M.area_groups(latlon, seed)):
        raise ValueError("neighborhoods differ from model.area_groups")
    sets = {}
    for k, (_, test) in enumerate(GroupKFold(M.N_FOLDS).split(latlon, groups=km.labels_)):
        sets.update({int(a): k + 1 for a in set(km.labels_[test])})
    return km, sets


def tract_shapes(rings, geoids, origin):
    """Shapely polygons of tracts in km around an origin."""
    out = {}
    for g in geoids:
        polys = [Polygon(np.c_[D.to_km(r[:, 0], r[:, 1], origin)]) for r in rings[g] if len(r) > 3]
        out[g] = shapely.make_valid(shapely.union_all([p.buffer(0) for p in polys]))
    return out


def geom_patch(geom, **kw):
    """One path patch for a shapely polygon or multipolygon."""
    paths = []
    for p in getattr(geom, "geoms", [geom]):
        if p.geom_type != "Polygon":
            continue
        paths += [Path(np.asarray(p.exterior.coords), closed=True)]
        paths += [Path(np.asarray(r.coords), closed=True) for r in p.interiors]
    return PathPatch(Path.make_compound_path(*paths), **kw)


def neighborhoods(km, ctx):
    """Neighborhood outlines dissolved from tracts, keyed by neighborhood label."""
    area_of = km.predict(ctx["tr"])
    return {int(a): shapely.union_all([ctx["shapes"][g] for g, x in zip(ctx["geoids"], area_of) if x == a]).buffer(0.05)
            for a in sorted(set(area_of))}


def inside(p, box):
    """Whether a point lies inside an x0, x1, y0, y1 box."""
    return box[0] < p.x < box[1] and box[2] < p.y < box[3]


def label_point(geom):
    """Label spot inside a neighborhood, on its largest piece when it spans islands."""
    if geom.area >= 400:
        geom = max(getattr(geom, "geoms", [geom]), key=lambda g: g.area)
    return geom.representative_point()


def clear_point(geom, p, pts, gap=2.0):
    """Nearest spot to p inside geom with no branch within gap km."""
    steps = np.arange(-8.0, 8.01, 0.5)
    cand = [shapely.Point(p.x + dx, p.y + dy) for dx in steps for dy in steps]
    cand = [q for q in cand if geom.contains(q) and np.hypot(*(pts - [q.x, q.y]).T).min() >= gap]
    return min(cand, key=p.distance) if cand else p


def label_spots(geo, sets, box, pts=None):
    """Test set number and label spot of each neighborhood shown in a box, kept off branch dots when given."""
    spots = []
    for a, geom in geo.items():
        p = label_point(geom)
        if pts is not None:
            p = clear_point(geom, p, pts)
        if inside(p, box) and not (box == ISLANDS_BOX and (inside(p, OAHU_BOX) or geom.area < 900)):
            spots.append((sets[a], p))
    return spots


def set_labels(ax, spots, fs):
    """Test set numbers, haloed in their neighborhood's color."""
    for k, p in spots:
        ax.text(p.x, p.y, str(k), ha="center", va="center", fontsize=fs, fontweight="bold", color=T.BG,
                zorder=6, path_effects=[patheffects.withStroke(linewidth=fs * 0.6, foreground=ROUND[k - 1])])


def draw_sets(ax, seed, ctx, box, kind):
    """One map with neighborhoods colored by test set, McCully's test set outlined and McCully starred."""
    lw, fs, big = STYLES[kind]
    km, sets = test_sets(ctx["t"], seed)
    geo = neighborhoods(km, ctx)
    mc_area = int(km.labels_[mccully_index(ctx["t"])])
    for a, geom in geo.items():
        ax.add_patch(geom_patch(geom, fc=ROUND[sets[a] - 1], ec=BORDER, lw=lw, zorder=1))
    group = shapely.union_all([g for a, g in geo.items() if sets[a] == sets[mc_area]])
    ax.add_patch(geom_patch(group, fc="none", ec=T.TEXT, lw=lw + 0.7, zorder=3))
    if fs:
        set_labels(ax, label_spots(geo, sets, box, ctx["pts"] if big else None), fs)
    if big:
        ax.scatter(ctx["pts"][:, 0], ctx["pts"][:, 1], s=3, color=T.BG, alpha=0.8, lw=0, zorder=4)
    ax.scatter([0], [0], marker="*", s=150 if fs else 60, color=T.TEXT, ec=T.BG, lw=0.8, zorder=7)
    ax.set_xlim(*box[:2])
    ax.set_ylim(*box[2:])
    ax.set_aspect("equal")
    ax.axis("off")
    return set_counts(seed, km, sets, geo, mc_area)


def set_counts(seed, km, sets, geo, mc_area):
    """McCully's test set, Oahu's neighborhood count and the branches around McCully on one map."""
    in_set = np.array([sets[int(a)] == sets[mc_area] for a in km.labels_])
    return {"map": seed + 1, "mccully_test_set": sets[mc_area],
            "neighborhoods_on_oahu": sum(inside(g.centroid, OAHU_BOX) for g in geo.values()),
            "mccully_neighborhood_branches": int((km.labels_ == mc_area).sum()),
            "mccully_test_set_branches": int(in_set.sum())}


def set_key(fig):
    """Test set colors with their numbers, the McCully marks and the split counts."""
    ax = fig.add_axes((0.80, 0.60, 0.19, 0.35))
    ax.axis("off")
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 5.2)
    ax.text(0, 5.05, f"Test set 1 to {M.N_FOLDS}", fontsize=10, va="center")
    for k, c in enumerate(ROUND):
        x, y = (k % 4) * 1.0, 4.1 - (k // 4) * 0.95
        ax.add_patch(Rectangle((x, y - 0.38), 0.85, 0.76, fc=c, ec=T.BG, lw=0.5))
        ax.text(x + 0.425, y, str(k + 1), ha="center", va="center", fontsize=9.5, fontweight="bold", color=T.BG)
    ax.add_line(Line2D([0.05, 0.8], [2.35, 2.35], color=T.TEXT, lw=1.5))
    ax.text(1.0, 2.35, "McCully's group", fontsize=9.5, va="center")
    ax.scatter([0.42], [1.65], marker="*", s=70, color=T.TEXT, ec=T.BG, lw=0.6)
    ax.text(1.0, 1.65, "CPB McCully", fontsize=9.5, va="center")
    ax.text(0, 0.85, f"{M.N_AREAS} neighborhoods per map", fontsize=10, va="center", color=T.PALE)
    ax.text(0, 0.2, f"{M.N_FOLDS} test sets per map, {M.N_SEEDS} maps", fontsize=10, va="center", color=T.PALE)


def map_context(d, rings):
    """Tract shapes of the main islands in km around McCully, with the branch points."""
    t, tracts = d["t"], d["tracts"]
    origin = (d["mc"]["lat"], d["mc"]["lon"])
    tr = tracts.set_index("GEOID")
    geoids = [g for g in tracts["GEOID"] if g in rings and tr.loc[g, "lon"] > -160.5 and tr.loc[g, "lat"] < 22.5]
    return {"t": t, "geoids": geoids, "shapes": tract_shapes(rings, geoids, origin),
            "tr": tr.loc[geoids, ["lat", "lon"]], "pts": np.c_[D.to_km(t["lon"], t["lat"], origin)]}


def islands_inset(fig, ctx):
    """Map 1 over all main islands, with Oahu's frame dashed."""
    ax = fig.add_axes((0.565, 0.55, 0.23, 0.38))
    draw_sets(ax, 0, ctx, ISLANDS_BOX, "inset")
    x0, x1, y0, y1 = OAHU_BOX
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=T.AXIS, lw=0.6, ls=(0, (2, 2)), zorder=8))
    fig.text(0.575, 0.955, "Map 1, all islands", fontsize=10, fontweight="bold", va="center")


def fig_groups(d, rings):
    """Every neighborhood colored by its test set: map 1 large with an all-islands inset, maps 2 to 5 small."""
    ctx = map_context(d, rings)
    plt.rcParams.update({"font.size": 10, "text.color": T.TEXT})
    fig = plt.figure(figsize=FIG_IN, dpi=DPI)
    numbers = [draw_sets(fig.add_axes((0.0, 0.0, 0.56, 0.93)), 0, ctx, OAHU_BOX, "big")]
    fig.text(0.01, 0.955, "Map 1", fontsize=12, fontweight="bold", va="center")
    islands_inset(fig, ctx)
    for i, seed in enumerate(range(1, M.N_SEEDS)):
        ax = fig.add_axes((0.575 + 0.21 * (i % 2), 0.05 + 0.27 * (1 - i // 2), 0.20, 0.21))
        numbers.append(draw_sets(ax, seed, ctx, OAHU_BOX, "thumb"))
        ax.set_title(f"Map {seed + 1}", loc="left", fontsize=10, fontweight="bold", color=T.TEXT, pad=1)
    set_key(fig)
    fig.savefig(OUT / "cv_groups.png", dpi=DPI, transparent=True)
    plt.close(fig)
    return pd.DataFrame(numbers)


def sketch_axes(ax, title):
    """Small sketch panel with a bold title and no frame."""
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=T.GOLD, pad=3)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(T.AXIS)


def jobs_axis(ax):
    """Log office jobs axis labeled in plain numbers."""
    ax.set_xlim(1.0, 5.0)
    ax.xaxis.set_major_locator(FixedLocator([2, 3, 4]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{10 ** v:,.0f}"))


def sketch_linear(ax, t):
    """Branch deposits against office jobs on log axes with the least-squares line."""
    xv, yv = np.log10(t[M.OFFICE].clip(lower=1)), np.log10(t["deposits"] / 1e3)
    ax.scatter(xv, yv, s=5, color=T.TEXT, alpha=0.55, lw=0)
    b, a = np.polyfit(xv, yv, 1)
    xs = np.array([xv.min(), xv.max()])
    ax.plot(xs, a + b * xs, color=T.GOLD, lw=2.2)
    sketch_axes(ax, "Linear: one fitted line")
    ax.set_xlabel("Office jobs, 10 min", fontsize=8.5)
    ax.set_ylabel("Deposits ($M)", fontsize=8.5)
    jobs_axis(ax)
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 3]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{10 ** v:,.0f}"))
    ax.tick_params(labelsize=7.5)


def node(ax, xy, text, gold=False):
    """Rounded box with centered text for the tree sketch."""
    ax.add_patch(FancyBboxPatch((xy[0] - 0.2, xy[1] - 0.075), 0.4, 0.15, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc=T.GOLD if gold else "none", ec=T.GOLD, lw=1.0))
    ax.text(*xy, text, ha="center", va="center", fontsize=8, color=T.BG if gold else T.TEXT,
            fontweight="bold" if gold else "normal")


def tree_layout(ax, tree):
    """Node positions of a depth-2 tree, drawing the yes and no edges."""
    pos = {0: (0.5, 0.86)}
    for i, (lo, hi) in enumerate(zip(tree.children_left, tree.children_right)):
        if lo < 0:
            continue
        x, y = pos[i]
        dx = 0.25 if i == 0 else 0.125
        for child, side, word in ((lo, -1, "yes"), (hi, 1, "no")):
            pos[child] = (x + side * dx, y - 0.36)
            ax.plot([x, x + side * dx], [y - 0.075, y - 0.36 + 0.075], color=T.AXIS, lw=0.9)
            ax.text(x + side * dx * 0.55, y - 0.18, word, ha="center", va="center", fontsize=7.5, color=T.PALE,
                    bbox={"fc": T.BG, "ec": "none", "pad": 0.5})
    return pos


def sketch_tree(ax, t):
    """Depth-2 regression tree on office jobs and branch age, drawn as yes and no splits with leaf deposits."""
    feats = t[[M.OFFICE, "age_yrs"]].to_numpy()
    tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=15, random_state=0).fit(feats, t["log_dep"]).tree_
    names = ["Office jobs", "Age"]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Tree: yes or no splits", loc="left", fontsize=10.5, fontweight="bold", color=T.GOLD, pad=3)
    leaves = []

    def label(i):
        f, thr = tree.feature[i], tree.threshold[i]
        return f"{names[f]} < {thr:,.0f}" if f == 0 else f"{names[f]} < {thr:.0f} yr"

    pos = tree_layout(ax, tree)
    for i, xy in pos.items():
        if tree.children_left[i] < 0:
            dep = float(np.exp(tree.value[i].ravel()[0])) / 1e3
            leaves.append(dep)
            ax.text(xy[0], xy[1], f"${dep:,.0f}M", ha="center", va="center", fontsize=8.5, color=T.BG,
                    fontweight="bold", bbox={"boxstyle": "round,pad=0.25", "fc": T.GOLD, "ec": "none"})
        else:
            node(ax, xy, label(i))
    return leaves


def sketch_knn(ax, t, k=5):
    """A mid-range branch with its k nearest branches by office jobs and age, the two inputs scaled alike, circled."""
    z = np.c_[np.log10(t[M.OFFICE].clip(lower=1)), t["age_yrs"]]
    zs = (z - z.mean(0)) / z.std(0)
    i = int(np.argmin(np.hypot(*(zs - np.median(zs, 0) - [0.4, 0.2]).T)))
    dist = np.hypot(*(zs - zs[i]).T)
    near = np.argsort(dist)[1:k + 1]
    ax.scatter(z[:, 0], z[:, 1], s=5, color=T.TEXT, alpha=0.45, lw=0)
    for j in near:
        ax.plot([z[i, 0], z[j, 0]], [z[i, 1], z[j, 1]], color=T.GOLD, lw=0.7, alpha=0.8)
    ax.scatter(z[near, 0], z[near, 1], s=34, fc="none", ec=T.GOLD, lw=1.2)
    ax.scatter([z[i, 0]], [z[i, 1]], marker="*", s=110, color=T.GOLD, ec=T.BG, lw=0.6, zorder=4)
    ax.annotate("Test branch", (z[i, 0], z[i, 1]), xytext=(-8, 9), textcoords="offset points", fontsize=8,
                color=T.TEXT, fontweight="bold", ha="right")
    sketch_axes(ax, f"KNN: average of {k} nearest")
    ax.set_xlabel("Office jobs, 10 min", fontsize=8.5)
    ax.set_ylabel("Branch age (yr)", fontsize=8.5)
    jobs_axis(ax)
    ax.yaxis.set_major_locator(FixedLocator([0, 50, 100]))
    ax.tick_params(labelsize=7.5)
    pred = float(np.exp(t["log_dep"].to_numpy()[near].mean()) / 1e3)
    ax.text(0.98, 0.97, f"Prediction ${pred:,.0f}M", transform=ax.transAxes, ha="right", va="top", fontsize=8,
            color=T.BG, fontweight="bold", bbox={"boxstyle": "round,pad=0.25", "fc": T.GOLD, "ec": "none"})
    return pred


def fig_models(t):
    """Three small sketches of how each model family predicts, from the 201 branches."""
    fig = plt.figure(figsize=(9.0, 1.75), dpi=DPI)
    gs = fig.add_gridspec(1, 3, left=0.06, right=0.99, top=0.84, bottom=0.25, wspace=0.32)
    sketch_linear(fig.add_subplot(gs[0]), t)
    leaves = sketch_tree(fig.add_subplot(gs[1]), t)
    knn = sketch_knn(fig.add_subplot(gs[2]), t)
    fig.savefig(OUT / "model_sketches.png", dpi=DPI)
    plt.close(fig)
    return {"tree_leaves_m": [round(v) for v in leaves], "knn_prediction_m": round(knn)}


def restyle_deck_figures():
    """Point deck_figures at the dark theme so its slide 6 charts redraw on the dark background."""
    D.BLUE, D.GRAY, D.AXIS, D.INK = T.GOLD, T.TERRA, T.AXIS, T.TEXT
    D.GRID, D.LAND, D.LIGHT, D.WHITE = T.GRID, LAND, T.TEAL_L, T.BG
    D.BAND_COLORS = (T.GOLD, T.TERRA_L, T.TEAL_L, LAND)
    D.OFFICE_COLORS = ("#1B4853", "#5A8890", T.TERRA_L, T.GOLD)
    D.HALO = [D.patheffects.withStroke(linewidth=2, foreground=T.BG)]
    plt.rcParams.update({"font.family": T.font_or_fallback(T.BODY_FONT), "font.size": 8, "text.color": T.TEXT,
                         "axes.labelcolor": T.TEXT, "axes.edgecolor": T.AXIS, "xtick.color": T.TEXT,
                         "ytick.color": T.TEXT, "axes.facecolor": "none", "figure.facecolor": "none",
                         "savefig.facecolor": "none", "savefig.transparent": True, "legend.labelcolor": T.TEXT})


def slide6(d, rings):
    """Redraw the three preprocessing charts of slide 6 in the dark theme."""
    restyle_deck_figures()
    D.TITLE_PT = 10.5
    return [D.fig_filter(d["br"]).name, D.fig_log(d["t"]).name, D.fig_office(d["tracts"], rings, d["mc"]).name]


def main():
    """Write every themed figure and print the numbers they show."""
    T.use_fonts()
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    rings = D.tract_rings()
    print(fig_groups(d, rings).to_string(index=False))
    print(fig_models(d["t"]))
    D.OUT = OUT
    print(slide6(d, rings))


if __name__ == "__main__":
    main()
