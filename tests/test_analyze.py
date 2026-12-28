import calendar

import numpy as np
import pytest

from cutoff_eval import analyze

CFG = {"bootstrap": 60, "min_delta_bic": 10, "edge_months": 1.0, "min_drop": 0.1}
WINDOW = ("2025-01", "2026-12")


def test_month_index_and_back():
    assert analyze.month_index("2025-01-01", "2025-01") == 0
    assert analyze.month_index("2025-03-16", "2025-01") == pytest.approx(2 + 15 / 31)
    assert analyze.month_index("2026-12-31", "2025-01") == pytest.approx(23 + 30 / 31)
    for day in ("2025-01-01", "2025-07-15", "2026-02-28"):
        assert analyze.index_to_date(analyze.month_index(day, "2025-01"), "2025-01") == day


def synthetic(t0, low=0.2, high=0.85, w=0.6, per_month=20, seed=0):
    """Answers for 24 months x per_month facts drawn from a known sigmoid."""
    rng = np.random.default_rng(seed)
    answers = []
    for i in range(24):
        y, m = 2025 + i // 12, 1 + i % 12
        for k in range(per_month):
            day = 1 + int(rng.integers(0, calendar.monthrange(y, m)[1]))
            date = f"{y:04d}-{m:02d}-{day:02d}"
            p = analyze.sigmoid(analyze.month_index(date, "2025-01"), low, high, t0, w)
            answers.append({"fact_id": f"{i}-{k}", "event_date": date, "correct": bool(rng.random() < p)})
    return answers


@pytest.mark.parametrize("t0", [6.0, 14.5])
def test_recovers_known_cutoff(t0):
    res = analyze.analyze(synthetic(t0), WINDOW, CFG, seed=1)
    assert res["cutoff_found"]
    assert res["t0_months"] == pytest.approx(t0, abs=1.5)
    lo, hi = res["t0_ci90_months"]
    assert lo <= t0 <= hi
    assert res["low"] == pytest.approx(0.2, abs=0.1) and res["high"] == pytest.approx(0.85, abs=0.1)


def test_flat_data_gives_no_cutoff():
    rng = np.random.default_rng(2)
    answers = [{"fact_id": str(i), "event_date": f"{2025 + i % 2}-{1 + i % 12:02d}-10",
                "correct": bool(rng.random() < 0.25)} for i in range(480)]
    res = analyze.analyze(answers, WINDOW, CFG, seed=1)
    assert not res["cutoff_found"]
    assert "no cutoff" in res["verdict"]


def test_cutoff_before_window_is_not_reported():
    res = analyze.analyze(synthetic(-2.0), WINDOW, CFG, seed=1)  # model stopped learning before 2025
    assert not res["cutoff_found"]


def test_monthly_accuracy_wilson_interval():
    answers = [{"event_date": "2025-01-05", "correct": c} for c in [True] * 5 + [False] * 15]
    m = analyze.monthly_accuracy(answers, ["2025-01", "2025-02"])
    assert m[0]["acc"] == 0.25 and m[0]["lo"] < 0.25 < m[0]["hi"]
    assert m[1]["n"] == 0
