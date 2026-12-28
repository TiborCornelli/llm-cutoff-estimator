"""Plot how well data/articles.jsonl covers the window: per month and per section."""

import json
from collections import Counter
from pathlib import Path

from .news import month_range

# Reference palette (dataviz skill): one categorical slot + the blue sequential ramp.
BAR = "#257de0"
TEXT, TEXT_2, GRID, MISSING = "#191919", "#666666", "#e5e5e5", "#efefef"
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def count_coverage(articles: list[dict], months: list[str], sections: list[str]) -> dict:
    """Counts per month and per (section, month), plus sections not in the config."""
    cells = Counter((a["section"], a["published_at"][:7]) for a in articles)
    extra = sorted({s for s, _ in cells} - set(sections))
    rows = sections + extra
    return {
        "rows": rows,
        "totals": [sum(cells[(s, m)] for s in rows) for m in months],
        "grid": [[cells[(s, m)] for m in months] for s in rows],
    }


def plot_coverage(articles_path: Path, cfg: dict, out_path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    articles = [json.loads(l) for l in open(articles_path)] if articles_path.exists() else []
    months = [f"{y:04d}-{m:02d}" for y, m in month_range(cfg["window"]["start"], cfg["window"]["end"])]
    news_cfg = cfg["news"]
    target_cell = news_cfg["slots_per_month"] * news_cfg["articles_per_slot"]
    target_month = target_cell * len(news_cfg["sections"])
    cov = count_coverage(articles, months, news_cfg["sections"])
    fetched = [t > 0 for t in cov["totals"]]

    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.edgecolor": GRID})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(8, 0.32 * len(months) + 2), 7.5),
                                   gridspec_kw={"height_ratios": [1, 1.4]}, sharex=True)
    x = range(len(months))

    # Top: total per month vs. target
    ax1.bar(x, cov["totals"], width=0.8, color=BAR, zorder=2)
    ax1.axhline(target_month, color=TEXT_2, lw=1, ls="--", zorder=3)
    ax1.text(len(months) - 0.5, target_month, f" target {target_month}", va="bottom", ha="right",
             color=TEXT_2, fontsize=8)
    for i, ok in enumerate(fetched):
        if not ok:
            ax1.axvspan(i - 0.5, i + 0.5, color=MISSING, zorder=1, lw=0)
    if not all(fetched):
        ax1.text(0.01, 0.97, "grey = month not fetched yet", transform=ax1.transAxes,
                 va="top", fontsize=8, color=TEXT_2)
    ax1.set_ylim(0, target_month * 1.25)
    ax1.set_ylabel("articles")
    ax1.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.set_title(f"News coverage: {len(articles)} articles, "
                  f"{sum(fetched)}/{len(months)} months fetched", loc="left", fontsize=11)

    # Bottom: section x month heatmap (unfetched months greyed, not shown as 0)
    top = max([target_cell] + [v for row in cov["grid"] for v in row])
    cmap = LinearSegmentedColormap.from_list("ramp", ["#ffffff"] + RAMP)  # 0 = white
    norm = Normalize(0, top)
    grid = [[v if fetched[j] else float("nan") for j, v in enumerate(row)] for row in cov["grid"]]
    cmap.set_bad(MISSING)
    im = ax2.imshow(grid, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    for r, row in enumerate(cov["grid"]):
        for j, v in enumerate(row):
            if fetched[j] and v < target_cell:  # flag shortfalls with their count
                ax2.text(j, r, str(v), ha="center", va="center", fontsize=7, color=TEXT)
    ax2.set_yticks(range(len(cov["rows"])), cov["rows"])
    ax2.set_xticks(list(x), months, rotation=90)
    ax2.set_xticks([i - 0.5 for i in x], minor=True)
    ax2.set_yticks([r - 0.5 for r in range(len(cov["rows"]))], minor=True)
    ax2.grid(which="minor", color="#ffffff", lw=2)
    ax2.tick_params(which="minor", length=0)
    ax2.set_xlabel("month published  (numbers = cells below the per-section target of "
                   f"{target_cell})")
    # Colorbar outside the axes so both panels keep the same width and months line up.
    cax = ax2.inset_axes([1.01, 0, 0.012, 1])
    cbar = fig.colorbar(im, cax=cax)
    cbar.outline.set_visible(False)
    cbar.set_label("articles per section")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor="#ffffff", bbox_inches="tight")
    plt.close(fig)
    print(f"Coverage plot: {out_path}")
    return out_path
