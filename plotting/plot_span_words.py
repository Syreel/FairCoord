"""Draw the words of the attack: per operation its most attacked groups and selected communities, or every community.
Usage: python plotting/plot_span_words.py selected   (figures/results/<op>_span_words.png, <op>_span_communities.png)
       python plotting/plot_span_words.py appendix   (figures/appendix/span_communities/<corpus>_span_<n>.png)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plotting"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage4_analysis/method"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage1_coordination/method"))
# Imported first: it selects the non-interactive backend and installs the shared rcParams.
import figure_style as fs  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from config import OPERATIONS as OPS  # noqa: E402
from common import EXCLUDED  # noqa: E402

CORPORA = ["venezuela1_full", "ecuador_full", "uae_full", "iran1_full"]
TOP_WORDS = 5
MISSING: set[str] = set()   # Arabic words drawn without a gloss, reported at the end


def is_arabic(text: str) -> bool:
    """Tell whether a text holds Arabic letters.

    :param text: [str] Text.
    :return: [bool] True if it does.
    """
    return any("\u0600" <= ch <= "\u06ff" for ch in text)


def plain_gloss(gloss: str) -> str:
    """Rewrite a gloss without brackets, which would double up inside the brackets around it:
    "takfir (declaring Muslims apostates)" becomes "takfir: declaring Muslims apostates".

    :param gloss: [str] Gloss.
    :return: [str] Gloss without brackets.
    """
    return re.sub(r" \(([^)]*)\)", r": \1", gloss).replace("(", "").replace(")", "")


def glosses(csv_dir: Path) -> dict[str, str]:
    """Read the author's glosses of the non-English words (span_glosses.csv).

    :param csv_dir: [Path] Folder of span_glosses.csv.
    :return: [dict] Gloss of each word.
    """
    g = pd.read_csv(csv_dir / "span_glosses.csv")
    return dict(zip(g["word"], g["gloss"]))


def with_flags(t: pd.DataFrame) -> pd.DataFrame:
    """Read the names_group column as bool, a missing value as False.

    :param t: [pd.DataFrame] Words.
    :return: [pd.DataFrame] A copy with names_group as bool.
    """
    t = t.copy()
    t["names_group"] = t["names_group"].fillna(False).astype(bool)
    return t


def attack_only(t: pd.DataFrame) -> pd.DataFrame:
    """Drop the words that merely name the group: they are not how the attack is worded.

    :param t: [pd.DataFrame] Words.
    :return: [pd.DataFrame] Words of the attack.
    """
    return t[~t["names_group"].fillna(False)] if "names_group" in t.columns else t


def community_attacks(corpus: str, hate_dir: str) -> pd.DataFrame:
    """Count the attacks per community and group, and the share of that community's attacks each is.

    Measured inside the community, not over the corpus: a corpus-wide share would give every
    community the same columns and hide exactly what the figure is for.

    :param corpus: [str] Corpus, as <op>_full.
    :param hate_dir: [str] Folder of the stage-3 files.
    :return: [pd.DataFrame] Columns community, group, attacks, share (%).
    """
    d = pd.read_csv(f"{hate_dir}/{corpus}.csv",
                    usecols=["community", "isControl", "groups", "is_hate"], low_memory=False)
    d = d[d["is_hate"].astype(str).str.lower().isin(("true", "1", "1.0"))]
    d = d[~d["isControl"].astype(str).str.lower().isin(("true", "1"))].dropna(subset=["community"])
    d = d.assign(group=d["groups"].astype(str).str.split("|")).explode("group")
    d = d[~d["group"].isin(EXCLUDED) & (d["group"] != "nan")]
    t = d.groupby(["community", "group"]).size().rename("attacks").reset_index()
    t["share"] = t["attacks"] / t.groupby("community")["attacks"].transform("sum") * 100
    return t


# Hashtags with no place to break, split where their words join (hyphen added), as BREAKS.
HAND_BREAKS = {"#nowomennofly": ("#nowomen-", "nofly"), "#stophouthicrimes": ("#stophouthi-", "crimes"),
                 "#iranstopbackinghouthis": ("#iranstop-", "backing-", "houthis"),
                 "#parlamericas2018": ("#parlamericas-", "2018"), "#syria-#iraqi-#region": ("#syria-", "#iraqi-#region"),
                 "#banwahhabism": ("#ban-", "wahhabism"), "indoctrination": ("indoctri-", "nation")}


_MEASURE: dict = {}   # one renderer at 72 dpi, so a text width comes out in points


def text_in(text: str, prop) -> float:
    """Measure the width of a text as the renderer draws it.

    :param text: [str] Text.
    :param prop: [FontProperties] Font.
    :return: [float] Width in inches.
    """
    if "r" not in _MEASURE:
        _MEASURE["r"] = plt.figure(dpi=72).canvas.get_renderer()
    return _MEASURE["r"].get_text_width_height_descent(text, prop, ismath=False)[0] / 72


def greedy(text: str, room: float, prop) -> list[str]:
    """Break a text into lines no wider than `room`, after a space, underscore or semicolon; a piece with no such
    place (a CamelCase hashtag) is cut before a capital; one that still does not fit stays whole.

    :param text: [str] Text.
    :param room: [float] Width of a line in inches.
    :param prop: [FontProperties] Font.
    :return: [list] Lines.
    """
    lines = [""]
    for tok in re.findall(r"[^ _;؛]+[ _;؛]*", text) or [text]:
        if lines[-1] and text_in((lines[-1] + tok).rstrip(), prop) > room:
            lines.append("")
        lines[-1] += tok
    out = []
    for x in lines:
        while text_in(x.rstrip(), prop) > room and (c := [i for i, ch in enumerate(x) if ch.isupper() and 2 < i < len(x) - 2]):
            fit = [k for k in c if text_in(x[:k], prop) <= room]
            i = max(fit) if fit else c[0]
            out.append(x[:i])
            x = x[i:]
        out.append(x)
    return [x.rstrip(" ") for x in out]


def word_lines(word: str, gloss: dict[str, str], geom: tuple) -> list[list[tuple[str, str]]]:
    """Lay out a bar word with its gloss in brackets: the gloss goes on the word's line when both fit, else on the
    lines under it.

    :param word: [str] Word.
    :param gloss: [dict] Gloss of each non-English word.
    :param geom: [tuple] Panel geometry of draw_appendix (room in inches, word and gloss fonts at 4, 5, 6).
    :return: [list] Lines, each a list of (text, "w" for the word or "g" for the gloss).
    """
    room, wprop, gprop = geom[4], geom[5], geom[6]
    if text_in(word, wprop) <= room:
        wl = [word]
    elif word in HAND_BREAKS:
        wl = list(HAND_BREAKS[word])
    else:
        wl = greedy(word, room, wprop)
    lines = [[(x, "w")] for x in wl]
    if word not in gloss or gloss[word].lower() == word.lower():
        return lines
    g = "(" + plain_gloss(gloss[word]) + ")"
    if text_in(wl[-1], wprop) + GAP_IN + text_in(g, gprop) <= room:
        lines[-1].append((g, "g"))
    else:
        lines += [[(x, "g")] for x in greedy(g, room, gprop)]
    return lines


GAP_IN = 0.1   # space between a word and its gloss on the same line, in inches


def line_in(text: str, font: float) -> float:
    """Measure the height of one line: the Arabic font sits taller than the serif.

    :param text: [str] Text of the line.
    :param font: [float] Type size in points.
    :return: [float] Height in inches.
    """
    return font * (1.4 if is_arabic(text) else 1.2) / 72


def word_height(word: str, gloss: dict[str, str], geom: tuple, font: float) -> float:
    """Measure the height of a bar word with its gloss, as word_lines lays them out.

    :param word: [str] Word.
    :param gloss: [dict] Gloss of each non-English word.
    :param geom: [tuple] Panel geometry of draw_appendix.
    :param font: [float] Type size in points.
    :return: [float] Height in inches.
    """
    return sum(max(line_in(x, font) for x, _ in ln) for ln in word_lines(word, gloss, geom))


def cell_grid(ax, t: pd.DataFrame, colour: str, vmax: float, gloss: dict[str, str], fp, geom: tuple,
              font: float, rank_h: list[float]) -> None:
    """Draw one appendix panel, in inches down the axes: per rank a slot as tall as that rank needs in the row, with
    the value, a bar over the slot, and the word followed by its gloss in brackets (on the next line if it does not
    fit). Draws as many words as rank_h has slots.

    :param ax: [Axes] Panel.
    :param t: [pd.DataFrame] Words of the attack.
    :param colour: [str] Bar colour.
    :param vmax: [float] Value of the longest bar.
    :param gloss: [dict] Gloss of each non-English word.
    :param fp: [FontProperties] Arabic font.
    :param geom: [tuple] Panel geometry of draw_appendix.
    :param font: [float] Type size in points.
    :param rank_h: [list] Height of each slot in inches.
    """
    xv, xb, xt, blen, pw = geom[0], geom[1], geom[2], geom[3], geom[7]
    gprop = geom[6]
    total = sum(rank_h)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_ylim(total, 0)
    t = t.nlargest(len(rank_h), "mean_shapley")
    if t.empty:
        ax.text(0.5, total / 2, "—", ha="center", va="center", fontsize=font, color=fs.FAINT)
    top_y = 0.0
    for i, w in enumerate(t.itertuples()):
        if is_arabic(w.norm) and w.norm not in gloss:
            MISSING.add(w.norm)
        mid = top_y + rank_h[i] / 2
        ax.text(xv, mid, f"{w.mean_shapley:.2f}", ha="right", va="center", fontsize=font, color=fs.MUTED, zorder=3)
        ax.barh(mid, blen * w.mean_shapley / vmax, left=xb, height=rank_h[i] - 0.06, color=colour, zorder=1)
        lines = word_lines(w.norm, gloss, geom)
        heights = [max(line_in(x, font) for x, _ in ln) for ln in lines]
        y = mid - sum(heights) / 2
        for ln, hgt in zip(lines, heights):
            x = xt
            for txt, kind in ln:
                kw = dict(fontproperties=fp) if kind == "w" else dict(fontsize=font, style="italic", color="black",
                                                                      gid="gloss")
                ax.text(x, y + hgt / 2, txt, ha="left", va="center", zorder=3, **kw)
                x += (text_in(txt, fp if kind == "w" else gprop) + GAP_IN) / pw
            y += hgt
        top_y += rank_h[i]

# Appendix images: in the style of the selected figures (gloss in brackets under the word, bars covering it,
# pastel coordinated / control colours), on a 16 in canvas to scale to the text width.
CANVAS_W, N_WORDS = 16.0, 5   # canvas width; words per panel
N_IMAGES = {"ecuador": 1, "iran1": 1, "venezuela1": 2, "uae": 2}   # author's layout, rows balanced across them
PER_ROW = {"iran1": 4}   # panels per row, 5 unless listed
PAGE_IN = 24.5   # tallest image before cropping: under 9.7 in at an A4 text width (6.3 in); more images if needed


def paginate(heights: list[float], budget: float) -> list[list[int]]:
    """Put the rows in images, in order, starting a new image whenever the next row would pass `budget`.

    :param heights: [list] Height of each row in inches.
    :param budget: [float] Tallest image in inches.
    :return: [list] Row indices of each image.
    """
    pages, cur, h = [], [], 0.1
    for i, rh in enumerate(heights):
        if cur and h + rh > budget + 1e-6:     # tolerance: sums of floats, not a real excess
            pages.append(cur)
            cur, h = [], 0.1
        cur.append(i)
        h += rh
    return pages + [cur]


def min_budget(heights: list[float], n_images: int) -> float:
    """Find the smallest image height that fits the rows in at most `n_images` images (rows kept in order).

    :param heights: [list] Height of each row in inches.
    :param n_images: [int] Images.
    :return: [float] Height in inches.
    """
    lo, hi = max(heights) + 0.1, sum(heights) + 0.1
    while hi - lo > 0.01:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if len(paginate(heights, mid)) <= n_images else (mid, hi)
    return hi


def layout(corpus: str, s3: Path, min_share: float, hate_dir: str):
    """Work out the rows, groups and tables of a corpus figure, without drawing. A group is a column when at least one
    community gives it min_share of its own attacks; communities are ranked by how much they attack (from target_lift).

    :param corpus: [str] Corpus, as <op>_full.
    :param s3: [Path] Folder of the stage-4 results.
    :param min_share: [float] Share of a community's attacks (%) that makes a group a column.
    :param hate_dir: [str] Folder of the stage-3 files.
    :return: [tuple] Community words of the attack, all community words, all
        side words, attacks, groups, rows and the value of the longest bar.
    """
    com_f = s3 / "explainability" / "csv" / f"{corpus}_span_words_by_community.csv"
    side_f = s3 / "explainability" / "csv" / f"{corpus}_span_words.csv"
    lift_f = s3 / "systematic_behaviour" / "csv" / f"{corpus}_target_lift.csv"
    com_all, side_all = with_flags(pd.read_csv(com_f)), with_flags(pd.read_csv(side_f))
    com, side = attack_only(com_all), attack_only(side_all)
    att = community_attacks(corpus, hate_dir)
    att = att[att["community"].isin(set(com["community"]))]
    top = att.groupby("group")["share"].max()
    groups = [g for g in top[top >= min_share].sort_values(ascending=False).index
              if g in set(com["group"]) | set(side.loc[side["side"] == "control", "group"])]
    if lift_f.exists():
        hits = pd.read_csv(lift_f).groupby("community")["n_hits"].first()
        order = [c for c in hits.sort_values(ascending=False).index if c in set(com["community"])]
        order += [c for c in com["community"].unique() if c not in order]
    else:
        order = com.groupby("community")["n_posts"].sum().sort_values(ascending=False).index.tolist()
    rows = [("community", c) for c in order] + [("control", None)]
    vmax = max(split(com_all)[0]["mean_shapley"].max(), split(side_all)[0]["mean_shapley"].max())
    return com, com_all, side_all, att, groups, rows, vmax


def draw_appendix(corpus: str, s3: Path, gloss: dict[str, str], min_share: float, hate_dir: str,
                  out_dir: Path) -> None:
    """Draw the appendix images of one operation: every panel with words of the attack (community x group, then
    control x group) in one sequence, PER_ROW per row, the rows balanced over N_IMAGES images, one more whenever an
    image would pass PAGE_IN. Cropped to the drawing but kept CANVAS_W wide; no title. A community with no word at all
    is named in the captions only.

    :param corpus: [str] Corpus, as <op>_full.
    :param s3: [Path] Folder of the stage-4 results.
    :param gloss: [dict] Gloss of each non-English word.
    :param min_share: [float] Share of a community's attacks (%) that makes a group a column.
    :param hate_dir: [str] Folder of the stage-3 files.
    :param out_dir: [Path] Output folder.
    """
    name = fs.corpus_label(corpus)
    com, com_all, side_all, att, groups, rows, vmax = layout(corpus, s3, min_share, hate_dir)
    F = 20.0                      # words, values and glosses (about 8 pt at an A4 text width)
    FT = F + 2                    # panel titles
    title_line = FT * 1.2 / 72    # one line of title, in inches
    fpF = fs.arabic_font(F)
    gloss_fp = fm.FontProperties(size=F, style="italic")

    def table(kind, key, g):
        """Words of a community (or of the control) on group g."""
        if kind == "community":
            return com_all[(com_all["community"] == key) & (com_all["group"] == g)]
        return side_all[(side_all["side"] == "control") & (side_all["group"] == g)]

    def n_acc(key):
        """Coordinated accounts of a community."""
        return int(com.loc[com["community"] == key, "n_accounts"].max())

    def share(key, g):
        """Share of a community's attacks on group g, as text."""
        s = att[(att["community"] == key) & (att["group"] == g)]
        return f"{s['share'].iat[0]:.0f}% of attacks" if len(s) else ""

    def cap(g):
        """Group name with a capital initial."""
        return g[0].upper() + g[1:]

    # Which groups carry words of the attack in each row.
    filled = {r: [g for g in groups if len(split(table(*r, g))[0])] for r in rows}
    empty = [k for (kind, k), f in filled.items() if kind == "community" and not f]
    single = [(k, f[0]) for (kind, k), f in filled.items() if kind == "community" and len(f) == 1]
    multi = [k for (kind, k), f in filled.items() if kind == "community" and len(f) > 1]
    slurs = sorted(SLURS & set(pd.concat([com_all["norm"], side_all["norm"]]).str.lower()))
    common = (f"Groups that take at least {min_share:.0f}% of some community's own attacks, drawn where the unit has "
              f"words of the attack on them. Bars: top {N_WORDS} words by mean Shapley value per occurrence on the "
              f"stage-3 classifier, one scale for the operation (maximum {vmax:.2f}); a word enters a list with at "
              f"least 10 posts from 5 accounts, and a community is drawn with at least 10 attacking accounts. Words "
              f"that name the group are left out (the classifier gives weight to the name alone). "
              + (f"Drawn as words of the attack although stage 2 reads them as naming the group, because they are "
                 f"slurs: {', '.join(slurs)}. " if slurs else "")
              + "Function words are removed (NLTK stopword lists for English, Spanish, French and Arabic); "
                "non-English words carry an author's gloss in brackets, cross-checked against NLLB-200 translations of the posts."
              + (" No word over the guards on any group: " + ", ".join(f"c{int(k)}" for k in empty) + "."
                 if empty else ""))

    # Three panels per row. Value column 0.75 in (a 26 pt "0.40"), bars from 0.85 in, words from 0.92 in, as figure
    # 2; a word or gloss may run into the gap before the next panel and is wrapped on its measured width.
    per_row, side_in, gap_w = PER_ROW.get(name, 5), 0.06, 0.2
    pw = (CANVAS_W - side_in - per_row * gap_w) / per_row   # the last panel keeps a gap to run into, as the others
    geom = (0.5 / pw, 0.56 / pw, 0.62 / pw, 0.72 * (pw - 0.56) / pw, pw - 0.62 + gap_w - 0.3, fpF, gloss_fp, pw)

    # All panels in one sequence (communities by attacks, then the control), PER_ROW per row, each labelled; rows are
    # packed into N_IMAGES images of balanced height (see the docstring).
    panels = []
    coord, ctrl = SIDE_COLOUR["coordinated"], SIDE_COLOUR["control"]
    title_fp = fm.FontProperties(size=FT)

    def heading(unit, g):
        """Put unit and group on one title line when it fits the panel, else on two."""
        one = f"{unit} · {cap(g)}"
        return [one] if text_in(one, title_fp) <= pw + gap_w - 0.15 else [unit, cap(g)]

    for k in multi + [k for k, _ in single]:
        for g in filled[("community", k)]:
            panels.append((table("community", k, g), coord, heading(f"c{int(k)}", g), f"c{int(k)}"))
    for g in filled[("control", None)]:
        panels.append((table("control", None, g), ctrl, heading("Control", g), "control"))

    spec = []
    # The control starts a row of its own, so it is never split from its other groups by a community.
    comm_p, ctrl_p = [q for q in panels if q[3] != "control"], [q for q in panels if q[3] == "control"]
    if len(panels) <= per_row:      # one row holds everything (ecuador): no need for a row of its own
        comm_p, ctrl_p = panels, []
    chunks = [comm_p[i:i + per_row] for i in range(0, len(comm_p), per_row)] \
        + [ctrl_p[i:i + per_row] for i in range(0, len(ctrl_p), per_row)]
    names_in = 0.05
    for chunk in chunks:
        rank_h = [0.4] * N_WORDS
        for t, _, _, _ in chunk:
            for i, w in enumerate(split(t)[0].nlargest(N_WORDS, "mean_shapley")["norm"]):
                rank_h[i] = max(rank_h[i], word_height(w, gloss, geom, F) + 0.06)
        title_in = 0.12 + max(len(c[2]) * title_line for c in chunk)
        spec.append((chunk, rank_h, title_in, names_in, title_in + sum(rank_h) + names_in + 0.15))
    heights = [r[4] for r in spec]
    # Images per operation (author's layout): rows balanced across them, as few rows per image as that allows.
    n_img = N_IMAGES[name]
    while min_budget(heights, n_img) > PAGE_IN and n_img < len(heights):
        n_img += 1          # one image more than asked, rather than one taller than a page
    budget = min_budget(heights, n_img)
    pages = [[spec[i] for i in idx] for idx in paginate(heights, budget)]

    for pno, page in enumerate(pages, 1):
        h = 0.1 + sum(r[4] for r in page)
        fig = plt.figure(figsize=(CANVAS_W, h))
        y = h - 0.1
        grid, units = [], []
        for chunk, rank_h, title_in, names_in, _ in page:
            y -= title_in
            ax_y = y - sum(rank_h)
            row = []
            for j, (t, colour, title, unit) in enumerate(chunk):
                units.append(unit)
                x0 = side_in + j * (pw + gap_w)
                ax = fig.add_axes((x0 / CANVAS_W, ax_y / h, pw / CANVAS_W, sum(rank_h) / h))
                cell_grid(ax, split(t)[0], colour, vmax, gloss, fpF, geom, F, rank_h)
                xc = (x0 + pw / 2) / CANVAS_W                   # centred on the panel: the most room either side
                ty = y + 0.06
                for txt in reversed(title):                      # bottom line first
                    fig.text(xc, ty / h, txt, ha="center", va="bottom", fontsize=FT, color="black")
                    ty += title_line
                row.append(ax)
            grid.append(row)
            y = ax_y - names_in - 0.15
        fit_labels(fig, grid, floor=22.0, split_below=0.0, pad_in=0.06)
        out = out_dir / f"{corpus}_span_{pno}.png"
        # Cropped to the drawing (savefig.bbox tight, the project default), but never narrower than the canvas: an
        # invisible line across the top keeps a short last row at 14 in, so every image scales the same. No title.
        fig.add_artist(plt.Line2D([0, 1], [1, 1], transform=fig.transFigure, alpha=0))
        fs.save(fig, out, note=(
            f"{name}, image {pno} of {len(pages)} ({', '.join(dict.fromkeys(units))}): words of the attack of the "
            f"coordinated accounts of each community (orange) and of the control (blue), one panel per group. "
            + common))


SHOW = {"jews": "Jews"}
GLOSS_NOTE = ("Non-English words carry the author's gloss, under the word in the bars and in its place "
              "in the line of group names, cross-checked against NLLB-200 translations of the posts.")
MIN_BARS = 5     # a community's group needs this many words of the attack to have a word list
SMALL = 7.0     # type size of the line of group names at the final page width
N_NAMES = 3      # group names listed under a panel
MIN_SHOW = 0.03  # the csv threshold (hate_spans.MIN_WEIGHT): no extra cut
# Words stage 2 reads as naming a group that the figures draw as words of the attack, because they are slurs:
# "feminazis" names women only as an insult. Declared in the caption.
SLURS = {"feminazis"}
# Both figures, one per operation at full text width: a 13.8 in canvas with 30 pt words, titles 32 and 34.
BIG_W, WORDS_FONT = 13.8, 30.0
WORDS_NAMES = 2             # group names under a panel, the two with the highest mean Shapley value
SIDE_COLOUR = {"coordinated": "#F4A582", "control": "#92C5DE"}   # the pastel ends of the diverging RdBu map
# Community figures (<op>_span_communities.png), in the style of the group figures: the communities to draw and,
# where fixed, their group; otherwise a community's most attacked group with at least one word of the attack.
# ecuador has no third community with a word list (c765: 13 attacks, no word in 10 posts), and c626 has two words.
COMMUNITY_FIGS = {"venezuela1": [14, 20, 150], "uae": [323, 374, 55], "ecuador": [418, 626], "iran1": [51, 62, 163]}
COMMUNITY_GROUP = {"iran1": "jews"}


def stopwords() -> set[str]:
    """Read NLTK's stopword lists of the four languages as one set, since a panel can mix them.

    Needs the corpus once: python -c "import nltk; nltk.download('stopwords')".

    :return: [set] Stopwords in lower case.
    """
    from nltk.corpus import stopwords as sw
    return {w.lower() for lang in ("english", "spanish", "french", "arabic") for w in sw.words(lang)}


STOP: set[str] = set()   # filled in main
GLOSS: dict[str, str] = {}   # author's glosses, filled in main: Arabic names are written in English


def top(t: pd.DataFrame, n: int = TOP_WORDS) -> pd.DataFrame:
    """Keep the words with the highest mean Shapley value.

    :param t: [pd.DataFrame] Words.
    :param n: [int] Words kept.
    :return: [pd.DataFrame] The top words.
    """
    return t.nlargest(n, "mean_shapley")


def split(t: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the words from MIN_SHOW into words of the attack (the bars) and words that name the group (the grey line).

    :param t: [pd.DataFrame] Words with their names_group flag.
    :return: [tuple] Words of the attack, words that name the group.
    """
    t = t[t["mean_shapley"] >= MIN_SHOW]
    names = t["names_group"] & ~t["norm"].str.lower().isin(SLURS)
    # Function words are removed from the bars; group names are never function words.
    return t[~names & ~t["norm"].str.lower().isin(STOP)], t[names]


def cut_point(word: str) -> int | None:
    """Find where to break a long name: after a semicolon, else at the underscore or space nearest the middle, else
    before the capital nearest the middle (CamelCase hashtags).

    :param word: [str] Name.
    :return: [int | None] Position of the break, None if there is nowhere to break.
    """
    semi = [i + 1 for i, ch in enumerate(word) if ch in ";\u061b"]
    if semi:
        return semi[0]
    for cuts in ([i + 1 for i, ch in enumerate(word) if ch in "_ "],
                 [i for i, ch in enumerate(word) if ch.isupper() and i > 1]):
        if cuts:
            return min(cuts, key=lambda i: abs(i - len(word) / 2))
    return None


def inner_cut(word: str) -> int | None:
    """Find a break as cut_point does, but never at the very end of the word (a trailing semicolon is not a break).

    :param word: [str] Name.
    :return: [int | None] Position of the break, None if there is nowhere to break.
    """
    c = cut_point(word)
    if c is None or c >= len(word.rstrip()):
        cuts = [i + 1 for i, ch in enumerate(word[:-1]) if ch in "_ "]
        return min(cuts, key=lambda i: abs(i - len(word) / 2)) if cuts else None
    return c


def break_name(word: str, width: int) -> list[str]:
    """Break a long name into pieces of at most `width` characters where it has a place to break (inner_cut).

    :param word: [str] Name.
    :param width: [int] Characters per piece.
    :return: [list] Pieces; one longer than `width` has no place to break.
    """
    out, todo = [], [word]
    while todo:
        w = todo.pop(0)
        c = inner_cut(w) if len(w) > width else None
        if c:
            todo[:0] = [w[:c].rstrip(), w[c:].lstrip()]
        else:
            out.append(w)
    return out


def names_text(n: pd.DataFrame, width: int = 30, n_names: int = N_NAMES) -> str:
    """Write the line of group names: 'group names:' on its own line, then the names, a new line when one would pass
    `width` characters; a longer name is broken where it can be (break_name), and a name that cannot be broken leaves
    its value to the next line.

    :param n: [pd.DataFrame] Words that name the group.
    :param width: [int] Characters per line.
    :param n_names: [int] Names listed.
    :return: [str] The text, empty if there are no names.
    """
    # A non-English name is written as its gloss, so the line reads in English; the gloss is the
    # author's, from span_glosses.csv (which holds only non-English words), and a name without one
    # stays as it is.
    items = [(GLOSS.get(r.norm, r.norm), f" ({r.mean_shapley:.2f})")
             for r in top(n, n_names).itertuples()]
    MISSING.update(r.norm for r in top(n, n_names).itertuples() if is_arabic(r.norm) and r.norm not in GLOSS)
    if not items:
        return ""
    lines = ["group names:", ""]
    for word, value in items:
        if lines[-1]:
            lines[-1] += ","
        segs = break_name(word, width)
        if len(segs[-1]) + len(value) <= width:
            segs[-1] += value
        else:
            segs.append(value.strip())
        if len(segs) == 1 and (not lines[-1] or len(lines[-1]) + 1 + len(segs[0]) <= width):
            lines[-1] += (" " if lines[-1] else "") + segs[0]
        elif lines[-1]:
            lines += segs
        else:
            lines[-1] = segs[0]
            lines += segs[1:]
    return "\n".join(l for l in lines if l)


def describe(label: str, t: pd.DataFrame) -> str:
    """Describe a panel in text: its bars and its group names with their values, glosses in brackets.

    :param label: [str] Panel.
    :param t: [pd.DataFrame] Words of the panel.
    :return: [str] Two lines.
    """
    a, n = split(t)
    bars = " | ".join(f"{r.norm}{' [' + GLOSS[r.norm] + ']' if r.norm in GLOSS else ''} "
                      f"{r.mean_shapley:.2f}" for r in top(a).itertuples())
    names = " | ".join(f"{r.norm}{' [' + GLOSS[r.norm] + ']' if r.norm in GLOSS else ''} "
                       f"{r.mean_shapley:.2f}" for r in top(n, N_NAMES).itertuples())
    return f"  {label}: {bars or '(no bars)'}\n      names: {names or '(none)'}"


def names_line(ax, n: pd.DataFrame, fp, size: float = SMALL, width: int = 30, color: str = fs.MUTED,
               n_names: int = N_NAMES) -> None:
    """Draw the grey italic line of group names under a panel; Arabic needs the Arabic font, which has no italic.

    :param ax: [Axes] Panel.
    :param n: [pd.DataFrame] Words that name the group.
    :param fp: [FontProperties] Arabic font.
    :param size: [float] Type size in points.
    :param width: [int] Characters per line.
    :param color: [str] Text colour.
    :param n_names: [int] Names listed.
    """
    text = names_text(n, width, n_names)
    if not text:
        return
    arabic = is_arabic(text)
    kw = dict(fontproperties=fm.FontProperties(fname=fp.get_file(), size=size)) if arabic \
        else dict(fontsize=size, style="italic")
    ax.text(0.0, TOP_WORDS - 0.12, text, ha="left", va="top", color=color, linespacing=1.1,
            zorder=3, clip_on=False, gid="names", **kw)


def fit_labels(fig, grid, floor: float = 5.0, split_below: float = 6.0, pad_in: float = 0.0) -> None:
    """Shrink only the labels that would reach the next panel's values (or the figure edge), and say which. A label
    may use the gap between panels.

    :param fig: [Figure] Figure.
    :param grid: [list] Rows of panels, left to right.
    :param floor: [float] Smallest type size in points.
    :param split_below: [float] Type size under which a label is put on two lines instead.
    :param pad_in: [float] Margin kept before the next panel, in inches.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    edge = fig.bbox.x1
    for row in grid:
        row = [ax for ax in row if ax.axison or ax.texts]
        for k, ax in enumerate(row):
            nxt = row[k + 1] if k + 1 < len(row) else None
            # Up to the next panel's left edge: past it, that panel's background hides the text.
            limit = nxt.get_window_extent(r).x0 - 2 - pad_in * fig.dpi if nxt is not None else edge
            for t in ax.texts:
                box = t.get_window_extent(r)
                if box.x1 <= limit or box.width == 0:
                    continue
                size0 = t.get_fontsize()
                need = size0 * (limit - box.x0) / box.width
                text = t.get_text()
                cuts = [i for i, ch in enumerate(text) if ch in "_;\u061b"]
                if t.get_style() == "normal" and t.get_gid() not in ("names", "gloss") and need < split_below and cuts:
                    # A long word (not a gloss): two lines, cut after the Arabic semicolon if it has
                    # one, else at the underscore nearest the middle, and lifted towards the row above.
                    semi = [i for i in cuts if text[i] in ";\u061b"]
                    i = semi[0] if semi else min(cuts, key=lambda k: abs(k - len(text) / 2))
                    parts = (text[:i + 1], text[i + 1:])
                    t.set_text("\n".join(parts))
                    t.set_linespacing(1.0)
                    y = t.get_position()[1]
                    t.set_y(y - (0.25 if y < 0.5 else 0.12))   # the first row has room above
                    fig.canvas.draw()
                    box = t.get_window_extent(r)
                    need = size0 * (limit - box.x0) / box.width
                size = min(size0, max(floor, need))
                print(f"    {size:.1f} pt: {t.get_text()!r}")
                t.set_fontsize(size)


# Long words with no place to break, split by hand where the hashtag joins two words (hyphen added).
BREAKS = {"#zionistterroristoccupation": ("#zionistterrorist-", "occupation"),
          "#parlamericas2018": ("#parlamericas-", "2018"),
          "#iranstopbackinghouthis": ("#iranstopbacking-", "houthis")}
BAR_CHARS = 15   # about what fits beside the value column at 22 pt


def wrap_word(word: str, chars: int = BAR_CHARS) -> str:
    """Put a bar word too long for its panel on two lines: at the underscore nearest the middle, else as BREAKS says.

    :param word: [str] Word.
    :param chars: [int] Characters that fit in the panel.
    :return: [str] The word, with a line break if needed.
    """
    if len(word) <= chars:
        return word
    if word in BREAKS:
        return "\n".join(BREAKS[word])
    pieces = break_name(word, chars)
    return "\n".join(pieces[:1] + ["".join(pieces[1:])]) if len(pieces) > 1 else word


# Panel geometry, as fractions of the panel width: value right edge, bar start, word start, longest bar, and the
# characters a bar word may take before it is wrapped. The panels are half the canvas wide.
GEOM_STACKED = (0.135, 0.15, 0.16, 0.6, 29)   # at WORDS_FONT (30 pt)


def cell_big(ax, t: pd.DataFrame, colour: str, vmax: float, gloss: dict[str, str], fp, geom: tuple,
             font: float) -> None:
    """Draw a panel of the top words of the attack, with a value column wide enough for the number and bars tall
    enough to hold a non-English word and, right under it, its gloss in brackets.

    :param ax: [Axes] Panel.
    :param t: [pd.DataFrame] Words of the attack.
    :param colour: [str] Bar colour.
    :param vmax: [float] Value of the longest bar.
    :param gloss: [dict] Gloss of each non-English word.
    :param fp: [FontProperties] Arabic font.
    :param geom: [tuple] Panel geometry, as GEOM_STACKED, optionally with the characters a gloss may take.
    :param font: [float] Type size in points.
    """
    xv, xb, xt, blen, chars = geom[:5]
    gchars = geom[5] if len(geom) > 5 else 999   # a longer gloss goes on two lines (the row has room for three)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_ylim(TOP_WORDS - 0.5, -0.5)
    t = t.nlargest(TOP_WORDS, "mean_shapley")
    if t.empty:
        ax.text(0.5, TOP_WORDS / 2 - 0.5, "\u2014", ha="center", va="center", fontsize=font, color=fs.FAINT)
        return
    for i, w in enumerate(t.itertuples()):
        if is_arabic(w.norm) and w.norm not in gloss:
            MISSING.add(w.norm)
        ax.text(xv, i, f"{w.mean_shapley:.2f}", ha="right", va="center", fontsize=font, color=fs.MUTED,
                zorder=3)
        ax.barh(i, blen * w.mean_shapley / vmax, left=xb, height=0.9, color=colour, zorder=1)
        if w.norm in gloss and gloss[w.norm].lower() != w.norm.lower():
            # Italic serif: the Arabic font has no italic, and the gloss reads as the author's, not the post's.
            g = plain_gloss(gloss[w.norm])
            if len(w.norm) > chars:
                # A word too long for the panel, with its gloss: the word on two lines above the middle of the slot,
                # the gloss (on two lines if long) under it. The caller gives such rows a taller slot.
                pieces = break_name(g, max(gchars, len(g) // 2 + 1)) if len(g) > gchars else [g]
                gl = pieces[0] if len(pieces) == 1 else \
                    pieces[0] + "\n" + (" ".join(pieces[1:]) if " " in g else "".join(pieces[1:]))
                ax.text(xt, i - 0.02, wrap_word(w.norm, chars), ha="left", va="bottom", fontproperties=fp,
                        linespacing=1.0, zorder=3)
                ax.text(xt, i + 0.02, f"({gl})", ha="left", va="top", fontsize=font, style="italic", color="black",
                        linespacing=0.95, zorder=3, gid="gloss")
                continue
            if len(g) > gchars:
                pieces = break_name(g, max(gchars, len(g) // 2 + 1))
                ax.text(xt, i - 0.27, w.norm, ha="left", va="center", fontproperties=fp, zorder=3)
                ax.text(xt, i + 0.18, f"({pieces[0]}\n{' '.join(pieces[1:]) if ' ' in g else ''.join(pieces[1:])})",
                        ha="left", va="center", fontsize=font, style="italic", color="black", linespacing=0.95,
                        zorder=3, gid="gloss")
                continue
            ax.text(xt, i - 0.2, w.norm, ha="left", va="center", fontproperties=fp, zorder=3)
            ax.text(xt, i + 0.22, f"({g})", ha="left", va="center", fontsize=font, style="italic",
                    color="black", zorder=3, gid="gloss")
        else:
            ax.text(xt, i, wrap_word(w.norm, chars), ha="left", va="center", fontproperties=fp, linespacing=1.0,
                    zorder=3)


def operation_note(op: str, words: pd.DataFrame, vmax: float) -> str:
    """Write the caption of an operation's group figure.

    :param op: [str] Operation.
    :param words: [pd.DataFrame] Words of the operation.
    :param vmax: [float] Value of the longest bar.
    :return: [str] Caption.
    """
    return (
        f"{op}: the two groups its coordinated accounts attack most, coordinated beside control. Bars: top "
        f"{TOP_WORDS} words of the attack by mean Shapley value per occurrence, one scale for the four operations "
        f"(maximum {vmax:.2f}); words that name the group are listed under the panel (first {WORDS_NAMES}). Function "
        f"words are removed (NLTK stopword lists for English, Spanish, French and Arabic). "
        + (f"Drawn as words of the attack although stage 2 reads them as naming the group, because they are "
           f"slurs: {', '.join(sorted(SLURS & set(words['norm'].str.lower())))}. "
           if SLURS & set(words["norm"].str.lower()) else "") + GLOSS_NOTE)


def draw_communities(op: str, panels: list, vmax: float, gloss, fp, out: Path) -> None:
    """Draw one operation's communities side by side on one row, at full text width. With one group for every panel,
    its name heads the figure; otherwise each panel has its own group header. Each panel is titled by its community.
    Panel geometry is set in inches, so values, bars and words keep their size whatever the panel count.

    :param op: [str] Operation.
    :param panels: [list] (community, group, words, communities with the same words) of each panel.
    :param vmax: [float] Value of the longest bar.
    :param gloss: [dict] Gloss of each non-English word.
    :param fp: [FontProperties] Arabic font.
    :param out: [Path] Output file.
    """
    F = WORDS_FONT   # as the group figures: 30 pt, titles 32 and 34, two group names in black
    groups = {g for _, g, _, _ in panels}
    one = len(groups) == 1
    n = len(panels)
    side_in, mid_in = 0.06, 0.35
    pw = (BIG_W - 2 * side_in - (n - 1) * mid_in) / n
    # Value column 0.85 in (a 30 pt "0.40"), bars from 0.95 in, words from 1.02 in; about 0.23 in per character.
    geom = (0.85 / pw, 0.95 / pw, 1.02 / pw, 0.72 * (pw - 0.95) / pw, int((pw - 1.02) / 0.23), int((pw - 1.02) / 0.195))
    # Rows grow when a gloss needs two lines (word plus two lines of gloss).
    wraps = any(len(gloss.get(w, "")) > geom[5] for _, _, t, _ in panels for w in top(split(t)[0])["norm"])
    # A glossed word too long for its panel takes four lines (cell_big): the slots grow again.
    long_glossed = any(w in gloss and len(w) > geom[4] for _, _, t, _ in panels for w in top(split(t)[0])["norm"])
    names_w = int(pw / 0.185)
    n_lines = max(names_text(split(t)[1], names_w, WORDS_NAMES).count("\n") + 1 for _, _, t, _ in panels)
    head_in, title_in, axes_in = 0.85, 0.95, (9.2 if long_glossed else 7.0 if wraps else 5.8)
    names_in = 0.35 + n_lines * F * 1.15 / 72
    h = head_in + title_in + axes_in + names_in
    fig = plt.figure(figsize=(BIG_W, h))
    row = []
    for j, (c, grp, t, same) in enumerate(panels):
        x0 = side_in + j * (pw + mid_in)
        ax = fig.add_axes((x0 / BIG_W, names_in / h, pw / BIG_W, axes_in / h))
        a, nm = split(t)
        cell_big(ax, a, SIDE_COLOUR["coordinated"], vmax, gloss, fp, geom=geom, font=F)
        names_line(ax, nm, fp, size=F, width=names_w, color="black", n_names=WORDS_NAMES)
        name = SHOW.get(grp, grp)
        label = f"c{c}" + (f" (= {', '.join(f'c{x}' for x in sorted(same))})" if same else "")
        ax.set_title(label, loc="center", x=geom[1] + geom[3] / 2, fontsize=F + 2, pad=8)
        if not one:
            # Groups differ between panels: each panel gets its group as a header, where the shared one would sit.
            fig.text((x0 + (geom[1] + geom[3] / 2) * pw) / BIG_W, 1 - 0.05 / h, name[0].upper() + name[1:],
                     ha="center", va="top", fontsize=F + 4)
        print(describe(f"{op} c{c}, {grp}", t))
        row.append(ax)
    if one:
        g = SHOW.get(next(iter(groups)), next(iter(groups)))
        fig.text(0.5, 1 - 0.05 / h, g[0].upper() + g[1:], ha="center", va="top", fontsize=F + 4)
    fit_labels(fig, [row], floor=12.0, split_below=15.0, pad_in=0.12)
    fs.save(fig, out, note=(
        f"{op}: words of the attack of the coordinated accounts of selected communities, on the group named in the "
        f"panel or above the figure (a community's most attacked group with words of the attack"
        + (f"; fixed to {SHOW.get(COMMUNITY_GROUP[op], COMMUNITY_GROUP[op])} here" if op in COMMUNITY_GROUP else "")
        + f"). Bars: top {TOP_WORDS} words by mean Shapley value per occurrence, same scale as the operation figures "
        f"(maximum {vmax:.2f}); a word enters a community's list with at least 10 posts from 5 accounts. Words that "
        f"name the group are listed under the panel (first {WORDS_NAMES}); function words are removed (NLTK stopword "
        f"lists). Communities in brackets have the same words. " + GLOSS_NOTE))


def draw_operation_stacked(op: str, groups: list[str], words: pd.DataFrame, vmax: float, gloss, fp, out: Path) -> None:
    """Draw one operation's two groups one under the other, each with its coordinated and control panel side by side,
    and no title. Panels are half the canvas wide, so long words and group names rarely wrap.

    :param op: [str] Operation.
    :param groups: [list] The two groups.
    :param words: [pd.DataFrame] Words of the operation.
    :param vmax: [float] Value of the longest bar.
    :param gloss: [dict] Gloss of each non-English word.
    :param fp: [FontProperties] Arabic font.
    :param out: [Path] Output file.
    """
    F = WORDS_FONT
    title_in, axes_in, names_in, gap_in = 1.5, 5.4, 1.9, 0.5
    block = title_in + axes_in + names_in
    h = 2 * block + gap_in
    side_in, mid_in = 0.06, 0.5
    pw = (BIG_W - 2 * side_in - mid_in) / 2
    fig = plt.figure(figsize=(BIG_W, h))
    grid = []
    for k, grp in enumerate(groups):
        block_top = h - k * (block + gap_in)          # top of this group's block, in inches from the bottom
        row = []
        for j, side in enumerate(("coordinated", "control")):
            x0 = side_in + j * (pw + mid_in)
            ax = fig.add_axes((x0 / BIG_W, (block_top - title_in - axes_in) / h, pw / BIG_W, axes_in / h))
            t = words[(words["side"] == side) & (words["group"] == grp)]
            a, n = split(t)
            cell_big(ax, a, SIDE_COLOUR[side], vmax, gloss, fp, geom=GEOM_STACKED, font=F)
            names_line(ax, n, fp, size=F, width=32, color="black", n_names=WORDS_NAMES)
            # Centred over the bar area (bar start to longest bar), not over the panel, whose right part is empty.
            ax.set_title(side, loc="center", x=GEOM_STACKED[1] + GEOM_STACKED[3] / 2, fontsize=F + 2, pad=8)
            print(describe(f"{op}, {grp}: {side}", t))
            row.append(ax)
        grid.append(row)
        name = SHOW.get(grp, grp)
        fig.text(0.5, (block_top - 0.05) / h, name[0].upper() + name[1:], ha="center", va="top", fontsize=F + 4)
    fit_labels(fig, grid, floor=12.0, split_below=15.0, pad_in=0.12)
    fs.save(fig, out, note=operation_note(op, words, vmax))


def draw_selected(args: argparse.Namespace) -> None:
    """Draw the figures of the main text: per operation its two most attacked groups, and its selected communities.

    :param args: [argparse.Namespace] Options of the selected command.
    """
    fs.PDF = True   # LaTeX takes the vector pdf next to the png
    csv = Path(args.csv_dir)
    gloss = glosses(csv)
    GLOSS.update(gloss)
    STOP.update(stopwords())
    words = {op: with_flags(pd.read_csv(csv / f"{op}_full_span_words.csv")) for op in OPS}
    comm = {op: with_flags(pd.read_csv(csv / f"{op}_full_span_words_by_community.csv")) for op in OPS}
    # Attacks per community and group, read once per operation from the stage-3 corpus.
    attacks = {op: community_attacks(f"{op}_full", args.hate_dir) for op in OPS}

    # ---- group figures: per operation, its two groups most attacked by the coordinated side ----------
    print("figures 1 (bars: top five words of the attack, mean Shapley; then the group names)")
    chosen = {}
    for op in OPS:
        dist = pd.read_csv(Path(args.dist_dir) / f"{op}_full_target_distribution.csv")
        chosen[op] = dist.sort_values("coordinated_n", ascending=False)["target"].head(2).tolist()
        print(f"  {op}: " + ", ".join(f"{gr} ({int(dist.set_index('target').at[gr, 'coordinated_n']):,} "
                                      f"coordinated attacks)" for gr in chosen[op]))
    # One scale for the four figures, so a bar means the same length in every operation.
    vmax = max(top(split(words[op][(words[op]["side"] == side) & (words[op]["group"] == grp)])[0])["mean_shapley"].max()
               for op in OPS for grp in chosen[op] for side in ("coordinated", "control"))
    fp_words = fs.arabic_font(WORDS_FONT)
    for op in OPS:
        draw_operation_stacked(op, chosen[op], words[op], vmax, gloss, fp_words,
                               Path(args.out_dir) / f"{op}_span_words.png")

    # ---- which communities have a word list, on their most attacked group with words ------------
    print("communities with a word list")
    panels = []
    for op in OPS:
        w = comm[op]
        att = attacks[op]
        att = att[att["community"].isin(set(w["community"]))]
        order = att.groupby("community")["attacks"].sum().sort_values(ascending=False).index
        shown = {}   # (group, words of the panel) -> community already drawn
        for c in order:
            a = att[att["community"] == c].sort_values("attacks", ascending=False)
            pick, why = None, []
            for r in a.itertuples():
                n_bars = len(split(w[(w["community"] == c) & (w["group"] == r.group)])[0])
                why.append(f"{r.group} {int(r.attacks)} attacks, {n_bars} words")
                if n_bars >= MIN_BARS:
                    pick = r.group
                    break
            if pick is None:
                print(f"  out  {op} c{int(c)}: no group with {MIN_BARS} words ({'; '.join(why)})")
                continue
            t = w[(w["community"] == c) & (w["group"] == pick)]
            # Same set of words of the attack and of names (order may differ by 0.01): merged.
            bars, n = split(t)
            key = (pick, frozenset(top(bars)["norm"]), frozenset(top(n, N_NAMES)["norm"]))
            first = " (most attacked)" if pick == a.iloc[0]["group"] else f" (after {'; '.join(why[:-1])})"
            if key in shown:
                # Same words as a community already drawn: said in that panel's title.
                print(f"  in   {op} c{int(c)}: {pick}{first} -- same words as c{shown[key][0]}, merged")
                shown[key][1].append(int(c))
                continue
            print(f"  in   {op} c{int(c)}: {pick}{first}")
            shown[key] = (int(c), [])
            panels.append([op, int(c), pick, t, shown[key][1]])

    # ---- community figures, one per operation: the selected communities ----------
    print("figures 2 (selected communities, one figure per operation)")
    merged = {(op, c): (pick, same) for op, c, pick, t, same in panels}
    for op, chosen_c in COMMUNITY_FIGS.items():
        w = comm[op]
        att = attacks[op]
        sel = []
        for c in chosen_c:
            if op in COMMUNITY_GROUP:
                grp = COMMUNITY_GROUP[op]
            else:
                a = att[att["community"] == c].sort_values("attacks", ascending=False)
                grp = next(r.group for r in a.itertuples()
                           if len(split(w[(w["community"] == c) & (w["group"] == r.group)])[0]) > 0)
            pick, same = merged.get((op, c), (grp, []))
            sel.append((c, grp, w[(w["community"] == c) & (w["group"] == grp)], same if pick == grp else []))
        vmax_c = max(vmax, max(top(split(t)[0])["mean_shapley"].max() for _, _, t, _ in sel))
        draw_communities(op, sel, vmax_c, gloss, fp_words, Path(args.out_dir) / f"{op}_span_communities.png")


def draw_all_communities(args: argparse.Namespace) -> None:
    """Draw the appendix images: every community and the control, per operation.

    :param args: [argparse.Namespace] Options of the appendix command.
    """

    s3 = Path(args.analysis_dir)
    gloss = glosses(s3 / "explainability" / "csv")
    GLOSS.update(gloss)
    STOP.update(stopwords())
    fs.PDF = True   # LaTeX takes the vector pdf next to the png
    for corpus in args.corpora:
        draw_appendix(corpus, s3, gloss, args.min_share, args.hate_dir, Path(args.out_dir))
    missing = sorted(MISSING)
    if missing:
        print(f"  {len(missing)} Arabic words drawn without a gloss: " + " ".join(missing))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("selected", help="Figures of the main text.")
    s.add_argument("--csv-dir", default="results/stage4_analysis/explainability/csv", help="Folder of the word csv.")
    s.add_argument("--dist-dir", default="results/stage4_analysis/fairness/csv",
                   help="Folder of the target distributions.")
    s.add_argument("--hate-dir", default="results/stage3_hate", help="Folder of the stage-3 files.")
    s.add_argument("--out-dir", default="figures/results")
    a = sub.add_parser("appendix", help="Images of the appendix.")
    a.add_argument("--corpora", nargs="+", default=CORPORA)
    a.add_argument("--analysis-dir", default="results/stage4_analysis", help="Folder of the stage-4 results.")
    a.add_argument("--hate-dir", default="results/stage3_hate", help="Folder of the stage-3 files.")
    a.add_argument("--min-share", type=float, default=10.0,
                   help="A group is a column if some community sends it this share of ITS attacks.")
    a.add_argument("--out-dir", default="figures/appendix/span_communities")
    args = ap.parse_args()
    (draw_selected if args.command == "selected" else draw_all_communities)(args)


if __name__ == "__main__":
    main()
