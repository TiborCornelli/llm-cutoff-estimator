"""Component 4: fit a sigmoid to a model's accuracy over event date.

acc(t) = low + (high - low) / (1 + exp((t - t0) / w))

t is measured in months since the window start (day resolution). t0 is the
estimated cutoff, w how gradually knowledge fades. The fit is maximum
likelihood on per-fact scores; the 90% interval for t0 comes from
bootstrapping over facts. A flat line is the alternative: if the sigmoid is not
clearly better (BIC) or t0 sits at the window edge, no cutoff is reported.
"""

import calendar
import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .news import month_range, parse_month

EPS = 1e-6


# ---------- time axis ----------

def month_index(day: str, start: str) -> float:
    """'2025-03-16' with start '2025-01' -> 2.5 (months since the start of the window)."""
    d = date.fromisoformat(day)
    y0, m0 = parse_month(start)
    days = calendar.monthrange(d.year, d.month)[1]
    return (d.year - y0) * 12 + (d.month - m0) + (d.day - 1) / days


def index_to_date(t: float, start: str) -> str:
    y0, m0 = parse_month(start)
    whole = math.floor(t)
    y, m = divmod(m0 - 1 + whole, 12)
    y, m = y0 + y, m + 1
    days = calendar.monthrange(y, m)[1]
    day = min(days, 1 + int((t - whole) * days + 1e-9))  # epsilon: 14/31*31 is 13.999...
    return date(y, m, day).isoformat()


# ---------- models ----------

def sigmoid(t, low, high, t0, w):
    return low + (high - low) / (1 + np.exp(np.clip((t - t0) / w, -50, 50)))


def nll(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return -float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_sigmoid(t: np.ndarray, y: np.ndarray, span: float, starts: list[tuple] | None = None) -> dict:
    """Maximum likelihood fit. Parameters: low, gap = high - low (>= 0), t0, w."""
    bounds = [(0.0, 0.6), (0.0, 1.0), (-3.0, span + 3.0), (0.1, 6.0)]

    def objective(x):
        low, gap, t0, w = x
        return nll(sigmoid(t, low, min(low + gap, 1.0), t0, w), y)

    if starts is None:
        starts = [(0.2, 0.5, t0, w) for t0 in np.linspace(1, span - 1, 8) for w in (0.5, 2.0)]
    best = None
    for x0 in starts:
        res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    low, gap, t0, w = best.x
    return {"low": float(low), "high": float(min(low + gap, 1.0)), "t0": float(t0), "w": float(w),
            "nll": float(best.fun)}


def fit_flat(y: np.ndarray) -> dict:
    p = float(np.mean(y))
    return {"p": p, "nll": nll(np.full_like(y, p, dtype=float), y)}


# ---------- analysis ----------

def fact_scores(answers: list[dict], start: str) -> tuple[np.ndarray, np.ndarray]:
    """Average the formulations of each fact; one (t, score) pair per fact."""
    by_fact = defaultdict(list)
    dates = {}
    for a in answers:
        by_fact[a["fact_id"]].append(float(a["correct"]))
        dates[a["fact_id"]] = a["event_date"]
    ids = sorted(by_fact)
    t = np.array([month_index(dates[i], start) for i in ids])
    y = np.array([np.mean(by_fact[i]) for i in ids])
    return t, y


def monthly_accuracy(answers: list[dict], months: list[str]) -> list[dict]:
    """Per month: accuracy over questions with a 95% Wilson interval."""
    out = []
    for m in months:
        ys = [float(a["correct"]) for a in answers if a["event_date"].startswith(m)]
        n = len(ys)
        if not n:
            out.append({"month": m, "n": 0, "acc": None, "lo": None, "hi": None})
            continue
        p, z = sum(ys) / n, 1.96
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        out.append({"month": m, "n": n, "acc": p, "lo": centre - half, "hi": centre + half})
    return out


def analyze(answers: list[dict], window: tuple[str, str], cfg: dict, seed: int) -> dict:
    start, end = window
    months = [f"{y:04d}-{m:02d}" for y, m in month_range(start, end)]
    span = float(len(months))
    t, y = fact_scores(answers, start)
    n = len(y)

    sig = fit_sigmoid(t, y, span)
    flat = fit_flat(y)
    bic_sig = 2 * sig["nll"] + 4 * math.log(n)
    bic_flat = 2 * flat["nll"] + 1 * math.log(n)
    delta_bic = bic_flat - bic_sig  # > 0: sigmoid better

    # Bootstrap over facts; each refit starts from the full-data optimum plus two spread starts.
    rng = np.random.default_rng(seed)
    x_best = (sig["low"], sig["high"] - sig["low"], sig["t0"], sig["w"])
    starts = [x_best, (0.2, 0.5, span * 0.25, 1.0), (0.2, 0.5, span * 0.75, 1.0)]
    t0s = []
    for _ in range(cfg["bootstrap"]):
        idx = rng.integers(0, n, n)
        t0s.append(fit_sigmoid(t[idx], y[idx], span, starts)["t0"])
    lo, hi = (float(v) for v in np.percentile(t0s, [5, 95]))

    edge = sig["t0"] < cfg["edge_months"] or sig["t0"] > span - cfg["edge_months"]
    found = delta_bic > cfg["min_delta_bic"] and not edge and sig["high"] - sig["low"] > cfg["min_drop"]
    if found:
        verdict = f"cutoff around {index_to_date(sig['t0'], start)}"
    elif edge:
        verdict = "no cutoff found in window (best fit at the edge)"
    else:
        verdict = "no cutoff found in window (sigmoid not clearly better than a flat line)"

    return {
        "verdict": verdict, "cutoff_found": bool(found),
        "t0": index_to_date(sig["t0"], start), "t0_ci90": [index_to_date(lo, start), index_to_date(hi, start)],
        "t0_months": sig["t0"], "t0_ci90_months": [lo, hi],
        "w_months": sig["w"], "low": sig["low"], "high": sig["high"],
        "flat_accuracy": flat["p"], "delta_bic": delta_bic, "n_facts": n,
        "monthly": monthly_accuracy(answers, months), "window": list(window),
    }


# ---------- plot ----------

BLUE, TEXT, TEXT_2, GRID, BAND = "#257de0", "#191919", "#666666", "#e5e5e5", "#cce3fd"


def plot(result: dict, model: str, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monthly = result["monthly"]
    span = len(monthly)
    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.edgecolor": GRID})
    fig, ax = plt.subplots(figsize=(max(8, 0.35 * span + 2), 4.5))

    if result["cutoff_found"]:
        lo, hi = result["t0_ci90_months"]
        ax.axvspan(lo, hi, color=BAND, lw=0, zorder=0, label="90% interval")
        ax.axvline(result["t0_months"], color=BLUE, lw=1, ls="--", zorder=1)
        ax.text(result["t0_months"], 1.02, f" t0 {result['t0']}", color=TEXT_2, fontsize=8, va="bottom")

    xs = [i + 0.5 for i, m in enumerate(monthly) if m["n"]]
    acc = [m["acc"] for m in monthly if m["n"]]
    err = [[m["acc"] - m["lo"] for m in monthly if m["n"]], [m["hi"] - m["acc"] for m in monthly if m["n"]]]
    ax.errorbar(xs, acc, yerr=err, fmt="o", ms=4, color=BLUE, ecolor="#9dc8f7", elinewidth=1.5, capsize=0,
                zorder=3, label="monthly accuracy (95% CI)")
    grid = np.linspace(0, span, 400)
    ax.plot(grid, sigmoid(grid, result["low"], result["high"], result["t0_months"], result["w_months"]),
            color=BLUE, lw=2, zorder=2, label="sigmoid fit")
    ax.axhline(0.25, color=TEXT_2, lw=1, ls=":", zorder=1)
    ax.text(span, 0.25, " chance 25%", color=TEXT_2, fontsize=8, va="center")

    ax.set_xlim(0, span)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([i + 0.5 for i in range(span)], [m["month"] for m in monthly], rotation=90)
    ax.set_ylabel("accuracy")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{model}: {result['verdict']}", loc="left", fontsize=11)
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor="#ffffff", bbox_inches="tight")
    plt.close(fig)


def write(result: dict, model: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fit.json").write_text(json.dumps({"model": model, **result}, indent=2))
    plot(result, model, out_dir / "curve.png")
