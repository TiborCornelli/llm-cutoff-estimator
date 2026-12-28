import json
from datetime import date

import pytest

from cutoff_eval import news

CFG = {
    "seed": 1,
    "window": {"start": "2024-01", "end": "2024-02"},
    "news": {
        "sections": ["world", "science"],
        "tag": "tone/news",
        "slots_per_month": 2,
        "articles_per_slot": 1,
        "max_words": 300,
        "min_words": 5,
        "page_size": 50,
        "max_calls_per_run": 100,
    },
}


def fake_result(i, section="world", type_="article", words=20, day="2024-01-01"):
    return {
        "id": f"{section}/{day}/story-{i}",
        "type": type_,
        "sectionId": section,
        "webPublicationDate": f"2024-01-{i:02d}T10:00:00Z",
        "webTitle": f"Headline {i}",
        "webUrl": f"https://www.theguardian.com/{section}/{i}",
        "fields": {"bodyText": " ".join(["word"] * words)},
    }


# ---------- dates ----------

def test_month_range_crosses_year():
    assert news.month_range("2024-11", "2025-02") == [(2024, 11), (2024, 12), (2025, 1), (2025, 2)]


def test_month_range_single_and_empty():
    assert news.month_range("2024-05", "2024-05") == [(2024, 5)]
    assert news.month_range("2024-06", "2024-05") == []


@pytest.mark.parametrize("year,month,n", [(2024, 2, 10), (2025, 2, 10), (2024, 1, 7), (2024, 4, 1)])
def test_month_slots_cover_month_without_gaps(year, month, n):
    slots = news.month_slots(year, month, n)
    assert len(slots) == n
    assert slots[0][0] == date(year, month, 1)
    assert slots[-1][1].month == month and (slots[-1][1].day in (28, 29, 30, 31))
    for (a_start, a_end), (b_start, _) in zip(slots, slots[1:]):
        assert a_start <= a_end
        assert (b_start - a_end).days == 1


def test_month_rng_is_deterministic_and_per_month():
    assert news.month_rng(1, 2024, 3).random() == news.month_rng(1, 2024, 3).random()
    assert news.month_rng(1, 2024, 3).random() != news.month_rng(1, 2024, 4).random()


# ---------- text ----------

def test_truncate_words():
    assert news.truncate_words("a b c", 5) == "a b c"
    assert news.truncate_words("a b c d", 2) == "a b ..."


def test_parse_result_filters():
    assert news.parse_result(fake_result(1), 5, 300)["article_id"] == "world/2024-01-01/story-1"
    assert news.parse_result(fake_result(1, type_="liveblog"), 5, 300) is None
    assert news.parse_result(fake_result(1, section="commentisfree"), 5, 300) is None
    assert news.parse_result(fake_result(1, words=3), 5, 300) is None


# ---------- fetch with a fake API ----------

class FakeClient(news.GuardianClient):
    """Real caching logic, fake network."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.requests = []

    def _get(self, params):
        self.calls += 1
        self.requests.append(params)
        return {"status": "ok", "results": [fake_result(i, params["section"], day=params.get("from-date", "x")) for i in range(1, 6)]}


def test_cache_avoids_second_call(tmp_path):
    client = FakeClient("k", tmp_path, max_calls=10)
    params = {"section": "world", "page": 1}
    assert client.search(params) == client.search(params)
    assert client.calls == 1


def test_quota_stops_uncached_calls(tmp_path):
    client = FakeClient("k", tmp_path, max_calls=1)
    client.search({"section": "a"})
    with pytest.raises(news.QuotaReached):
        client.search({"section": "b"})


def test_sample_is_balanced_and_reproducible(tmp_path, monkeypatch):
    monkeypatch.setattr(news, "GuardianClient", FakeClient)
    out = tmp_path / "articles.jsonl"
    first = news.fetch(CFG, "k", out, tmp_path / "cache")
    second = news.fetch(CFG, "k", out, tmp_path / "cache2")  # fresh cache, same seed

    assert [a["article_id"] for a in first] == [a["article_id"] for a in second]
    # 2 months x 2 sections x 2 slots x 1 article = 8 articles
    sections = [a["section"] for a in first]
    assert len(first) == 8 and sections.count("world") == 4 and sections.count("science") == 4
    lines = [json.loads(l) for l in out.read_text().splitlines()]
    assert set(lines[0]) == {"article_id", "published_at", "section", "headline", "text", "url"}


# ---------- coverage ----------

def test_count_coverage():
    from cutoff_eval.coverage import count_coverage
    arts = [{"section": "world", "published_at": "2024-01-05T00:00:00Z"},
            {"section": "world", "published_at": "2024-02-01T00:00:00Z"},
            {"section": "film", "published_at": "2024-02-03T00:00:00Z"}]
    cov = count_coverage(arts, ["2024-01", "2024-02"], ["world", "science"])
    assert cov["rows"] == ["world", "science", "film"]
    assert cov["totals"] == [1, 2]
    assert cov["grid"] == [[1, 1], [0, 0], [0, 1]]
