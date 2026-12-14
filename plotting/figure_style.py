"""Hold the type sizes, the palette and the save routine shared by every figure of the project."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Caption-ready mode: the title goes to <figure>.caption.txt instead of the image.
PAPER = os.environ.get("FAIRCOORD_PAPER", "") not in ("", "0", "false", "False")
# Also write a vector pdf next to every png, for LaTeX (off by default).
PDF = os.environ.get("FAIRCOORD_PDF", "") not in ("", "0", "false", "False")

# Okabe & Ito's qualitative palette: distinguishable under common colour-vision deficiencies.
BLACK, ORANGE, SKY = "#000000", "#E69F00", "#56B4E9"
GREEN, YELLOW, BLUE = "#009E73", "#F0E442", "#0072B2"
VERMILLION, PURPLE = "#D55E00", "#CC79A7"

# One meaning per colour in every figure: coordinated/hate vermillion, control blue, grey structural.
COORDINATED, CONTROL = VERMILLION, BLUE
HATE, OFFENSIVE = VERMILLION, ORANGE
MUTED, FAINT, GRID = "#595959", "#BFBFBF", "#B0B0B0"

# One colour per corpus, from the same palette, wherever corpora sit side by side.
CORPUS = {"venezuela1": BLUE, "ecuador": GREEN,
          "uae": ORANGE, "iran1": PURPLE}

# Single-hue sequential maps: blue for what a unit names (stage 2), red for its tone (stage 3).
SEQ_SHARE, SEQ_RATE = "Blues", "Reds"
# Diverging quantities (a lift, a z) centred on zero.
DIVERGING = "RdBu_r"

# Type sizes in points; 7 is the smallest readable at final print size.
BASE, SMALL, TINY = 9.0, 8.0, 7.0

# Big-type mode (`FAIRCOORD_BIG=1`): every canvas is BIG_WIDTH inches wide with all type at BIG_FONT (panel titles
# BIG_TITLE), so a figure scaled to the text width prints its type at about 18 * 6.5 / 13.8 = 8.5 pt whatever its
# original size. Opt-in per figure, through figsize() and lw(); figures that do not call them are unchanged.
BIG = os.environ.get("FAIRCOORD_BIG", "") not in ("", "0", "false", "False")
BIG_WIDTH, BIG_FONT, BIG_TITLE = 13.8, 18.0, 20.0
# `FAIRCOORD_BIG_FONT=22` sets another type size; titles stay 2 pt above it.
if os.environ.get("FAIRCOORD_BIG_FONT"):
    BIG_FONT = float(os.environ["FAIRCOORD_BIG_FONT"])
    BIG_TITLE = BIG_FONT + 2
if BIG:
    BASE = SMALL = TINY = BIG_FONT
_K = 1.0   # line and marker scale of the figure being drawn


def apply() -> None:
    """Install the project's rcParams; called on import, so importing this module is enough."""
    plt.rcParams.update({
        # Serif, to match a LaTeX body; ["cmr10"] would give literal Computer Modern.
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": True,
        "font.size": BASE,
        "axes.labelsize": BASE,
        "axes.titlesize": BIG_TITLE if BIG else BASE + 1,
        "figure.titlesize": BASE + 2,
        "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL,
        "legend.fontsize": SMALL,
        # Data ink over decoration: no box, no legend frame, faint grid.
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.linewidth": 0.6,
        "axes.edgecolor": MUTED,
        "legend.frameon": False,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": "black",
        "ytick.labelcolor": "black",
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.4,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })


def save(fig, path: str | Path, title: str | None = None, note: str | None = None) -> None:
    """Title the figure and save it at 300 dpi; in paper mode title and note go to <figure>.caption.txt instead.

    :param fig: [Figure] Figure to save.
    :param path: [str | Path] Output file; its parent folder is created.
    :param title: [str | None] Title, drawn above the figure outside paper mode.
    :param note: [str | None] Caption text, never drawn.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if PAPER:
        if title or note:
            caption = "\n\n".join(t for t in (title, note) if t)
            path.with_suffix(".caption.txt").write_text(caption + "\n")
    elif title:
        # Placed above everything drawn (tight bbox), so it never collides with panel titles.
        fig.canvas.draw()
        box = fig.get_tightbbox(fig.canvas.get_renderer())
        h = fig.get_figheight()
        fig.text(0.0, box.y1 / h + 0.10 / h, title, fontsize=BASE + 2, va="bottom", ha="left")
    fig.savefig(path)
    if PDF and path.suffix.lower() != ".pdf":
        fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print(f"  [figure] {path}")


def figsize(width: float, height: float, share: float = 1.0) -> tuple[float, float]:
    """Return the figure size to pass to plt.subplots.

    In big-type mode the canvas is widened to BIG_WIDTH * share with the same aspect, and the default line, marker,
    spine and grid widths are scaled by the same factor; explicit widths go through lw().

    :param width: [float] Width in inches outside big-type mode.
    :param height: [float] Height in inches outside big-type mode.
    :param share: [float] Fraction of the text width the figure will take, 0.5 for a subfigure side by side.
    :return: [tuple] Width and height, unchanged outside big-type mode.
    """
    global _K
    _K = BIG_WIDTH * share / width if BIG else 1.0
    if BIG:
        base = {"axes.linewidth": 0.6, "grid.linewidth": 0.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                "xtick.major.size": 3.5, "ytick.major.size": 3.5, "lines.linewidth": 1.5, "lines.markersize": 6.0,
                "patch.linewidth": 1.0}
        plt.rcParams.update({k: v * _K for k, v in base.items()})
    return width * _K, height * _K


def lw(x: float) -> float:
    """Scale a line width or marker size with the canvas of the figure being drawn (big-type mode).

    :param x: [float] Width or size outside big-type mode.
    :return: [float] Scaled width or size.
    """
    return x * _K


def arabic_font(size: float):
    """Return the Arabic font of the project at the given size, or the default font when it is not installed.

    :param size: [float] Type size in points.
    :return: [FontProperties] Font for text that may hold Arabic script.
    """
    from matplotlib import font_manager as fm
    font = Path("resources/fonts/NotoSansArabic-Regular.ttf")
    return fm.FontProperties(fname=str(font), size=size) if font.exists() else fm.FontProperties(size=size)


def signed(value: float, decimals: int = 1, unit: str = "") -> str:
    """Format a signed number with the typographic minus (U+2212), for text matplotlib does not format.

    :param value: [float] Number.
    :param decimals: [int] Decimals.
    :param unit: [str] Unit appended after a space, if any.
    :return: [str] Formatted number.
    """
    return f"{value:+.{decimals}f}".replace("-", "\u2212") + (f" {unit}" if unit else "")


def corpus_label(name: str) -> str:
    """Return the corpus name as a reader should see it: uae_full is the rebuild of uae, not another corpus.

    :param name: [str] Corpus name in the file names.
    :return: [str] Name without _full.
    """
    return name.replace("_full", "")


# Group names in the figures: short ones under the heatmap columns, full ones in legends and titles.
GROUP_SHORT = {"Muslims": "Muslims", "black people": "Black", "gay people": "Gay",
               "immigrants": "Immigr.", "jews": "Jews", "women": "Women"}
GROUP_NAME = {"Muslims": "Muslims", "black people": "Black people", "gay people": "Gay people",
              "immigrants": "Immigrants", "jews": "Jews", "women": "Women"}

# One fixed colour per group of the taxonomy, the same in every figure.
GROUP = {"Muslims": BLUE, "black people": VERMILLION, "gay people": GREEN,
         "immigrants": ORANGE, "jews": PURPLE, "women": SKY,
         "disabled people": BLACK, "indigenous people": YELLOW}


def group_colours(groups) -> dict:
    """Give each protected group its fixed colour; groups outside the taxonomy get spare colours.

    :param groups: [iterable] Groups.
    :return: [dict] Colour of each group.
    """
    spare = [c for c in (SKY, YELLOW, BLACK) if c not in GROUP.values()] or [MUTED]
    out, i = {}, 0
    for g in sorted(groups):
        if g in GROUP:
            out[g] = GROUP[g]
        else:
            out[g] = spare[i % len(spare)]
            i += 1
    return out


apply()
