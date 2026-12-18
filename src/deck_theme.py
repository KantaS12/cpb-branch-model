"""Colors, fonts and drawn decorations (linen background, gold lattice, marble corner) for the dark deck theme."""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.ndimage import gaussian_filter, map_coordinates

matplotlib.use("Agg")

BG, TEXT, GOLD, PALE = "#012732", "#FCFDFD", "#E2C07C", "#FCE49C"
TERRA, TERRA_L = "#C8876B", "#DBA892"
TEAL, TEAL_L, GRID, AXIS = "#0E3D48", "#2F5F69", "#1E4D58", "#8FB0B7"
ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = ROOT / "data" / "fonts"
OUT = ROOT / "results" / "deck"
BODY_FONT, TITLE_FONT, FALLBACK_FONT = "Barlow", "DM Serif Display", "DejaVu Sans"


def font_or_fallback(name):
    """The font name if matplotlib has it registered, else the default fallback font."""
    return name if name in {f.name for f in font_manager.fontManager.ttflist} else FALLBACK_FONT


def use_fonts():
    """Register Barlow and DM Serif Display from FONT_DIR and make Barlow the default, or fall back loudly."""
    for f in sorted(FONT_DIR.glob("*.ttf")):
        font_manager.fontManager.addfont(str(f))
    body = font_or_fallback(BODY_FONT)
    if body != BODY_FONT:
        print(f"{BODY_FONT} and {TITLE_FONT} are not in {FONT_DIR}, so the figures use {FALLBACK_FONT}. "
              "Run src/fetch_data.py to download them.")
    plt.rcParams.update({
        "font.family": body, "font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT,
        "axes.labelweight": "bold", "axes.edgecolor": AXIS, "axes.facecolor": "none", "figure.facecolor": "none",
        "savefig.facecolor": "none", "savefig.transparent": True, "xtick.color": TEXT, "ytick.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
    })
    return body


def rgb(hex_color):
    """Hex color as an RGB float array."""
    return np.array([int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)])


def linen(w=1920, h=1080, seed=0):
    """Dark teal background with a faint woven texture of fine horizontal and vertical threads."""
    rng = np.random.default_rng(seed)
    rows = gaussian_filter(rng.normal(0, 1, (h, 1)), (0.6, 0)) * np.ones((1, w))
    cols = gaussian_filter(rng.normal(0, 1, (1, w)), (0, 0.6)) * np.ones((h, 1))
    grain = gaussian_filter(rng.normal(0, 1, (h, w)), 0.7)
    tex = 0.010 * rows + 0.008 * cols + 0.006 * grain
    yy, xx = np.mgrid[0:h, 0:w]
    vignette = -0.018 * (((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2)
    return np.clip(rgb(BG)[None, None, :] + (tex + vignette)[..., None], 0, 1)


def lattice(w_in, h_in, cell=0.42, dpi=300):
    """Thin gold diamond lattice on a transparent strip, with every other diamond split by a cross line."""
    fig = plt.figure(figsize=(w_in, h_in), dpi=dpi)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w_in)
    ax.set_ylim(0, h_in)
    ax.axis("off")
    n = int(h_in / cell) + 3
    for k in range(-n, n + 1):
        y0 = k * cell
        ax.plot([0, w_in], [y0, y0 + w_in * 1.6], color=GOLD, lw=0.45, alpha=0.55)
        ax.plot([0, w_in], [y0, y0 - w_in * 1.6], color=GOLD, lw=0.45, alpha=0.55)
        if k % 3 == 0:
            ax.plot([0, w_in], [y0 + 0.5 * w_in * 1.6] * 2, color=TERRA, lw=0.45, alpha=0.6)
    return fig


def marble(w=900, h=900, seed=3, corner="top-right"):
    """Gold marble swirls fading out from one corner, drawn with repeatedly warped noise on a transparent image."""
    rng = np.random.default_rng(seed)

    def noise(scale):
        n = gaussian_filter(rng.normal(0, 1, (h, w)), scale)
        return n / n.std()

    yy, xx = np.indices((h, w), dtype=float)
    field = noise(60)
    for _ in range(3):
        field = map_coordinates(field, [yy + noise(70) * 90, xx + noise(70) * 90], mode="reflect")
    veins = np.exp(-np.abs(np.sin(field * 2.2 + noise(30) * 0.6)) * 10)
    veins += 0.5 * np.exp(-np.abs(np.sin(field * 7.0)) * 22)
    cx, cy = {"top-right": (w, 0), "bottom-left": (0, h), "top-left": (0, 0), "bottom-right": (w, h)}[corner]
    alpha = np.clip(1.25 - 1.5 * np.hypot((xx - cx) / w, (yy - cy) / h), 0, 1) ** 1.2
    alpha *= np.clip(gaussian_filter(rng.normal(0, 1, (h, w)), 45) * 3 + 0.6, 0, 1)
    alpha = np.clip(veins * alpha * 1.6, 0, 1)
    color = rgb(GOLD)[None, None, :] * (0.75 + 0.4 * gaussian_filter(rng.random((h, w)), 2)[..., None])
    return np.dstack([np.clip(color, 0, 1), alpha])


def main():
    """Write the background, lattice strips and marble corners."""
    OUT.mkdir(parents=True, exist_ok=True)
    plt.imsave(OUT / "bg_linen.png", linen())
    for name, size in {"lattice_side.png": (0.42, 5.625), "lattice_title.png": (0.5, 5.625)}.items():
        fig = lattice(*size)
        fig.savefig(OUT / name, transparent=True)
        plt.close(fig)
    plt.imsave(OUT / "marble_tr.png", marble(corner="top-right"))
    plt.imsave(OUT / "marble_bl.png", marble(seed=5, corner="bottom-left"))
    plt.imsave(OUT / "marble_edge.png", marble(w=500, h=1500, seed=7, corner="top-right"))


if __name__ == "__main__":
    main()
