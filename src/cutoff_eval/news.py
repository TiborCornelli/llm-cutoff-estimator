"""Component 1: a month- and section-balanced sample of Guardian news articles.

For every month in the window, the month is split into one date slot per
section (slots are shuffled with a seeded RNG), and each section is queried
once for its slot. That gives one API call per (month, section), spreads
articles across the whole month, and keeps the sample identical across reruns.
"""

import calendar
import hashlib
import json
import math
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

API_URL = "https://content.guardianapis.com/search"
EXCLUDED_SECTIONS = {"commentisfree"}  # opinion; the tone/news tag should already exclude it
MIN_SECONDS_BETWEEN_CALLS = 1.1        # developer key: max 1 call per second


# ---------- dates ----------

def parse_month(s: str) -> tuple[int, int]:
    year, month = str(s).split("-")
    return int(year), int(month)


def month_range(start: str, end: str) -> list[tuple[int, int]]:
    """Inclusive list of (year, month) from 'YYYY-MM' to 'YYYY-MM'."""
    y, m = parse_month(start)
    end_y, end_m = parse_month(end)
    out = []
    while (y, m) <= (end_y, end_m):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def month_slots(year: int, month: int, n: int) -> list[tuple[date, date]]:
    """Split a month into n contiguous, non-overlapping (from, to) date slots."""
    days = calendar.monthrange(year, month)[1]
    bounds = [round(i * days / n) for i in range(n + 1)]
    return [(date(year, month, bounds[i] + 1), date(year, month, bounds[i + 1])) for i in range(n)]


def month_rng(seed: int, year: int, month: int) -> random.Random:
    """Per-month RNG, so changing the window never changes other months' samples."""
    return random.Random(f"{seed}-{year:04d}-{month:02d}")


# ---------- text ----------

def truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    return " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")


def parse_result(r: dict, min_words: int, max_words: int) -> dict | None:
    """Turn one API result into an article record, or None if it should be skipped."""
    text = (r.get("fields") or {}).get("bodyText", "")
    if r.get("type") != "article" or r.get("sectionId") in EXCLUDED_SECTIONS:
        return None
    if len(text.split()) < min_words:
        return None
    return {
        "article_id": r["id"],
        "published_at": r["webPublicationDate"],
        "section": r["sectionId"],
        "headline": r["webTitle"],
        "text": truncate_words(text, max_words),
        "url": r["webUrl"],
    }


# ---------- API with disk cache ----------

class GuardianClient:
    def __init__(self, api_key: str, cache_dir: Path, max_calls: int):
        self.api_key = api_key
        self.cache_dir = cache_dir
        self.max_calls = max_calls
        self.calls = 0
        self._last_call = 0.0

    def _cache_path(self, params: dict) -> Path:
        key = json.dumps(params, sort_keys=True)  # the API key is never part of the cache key
        return self.cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.json"

    def search(self, params: dict) -> dict:
        path = self._cache_path(params)
        if path.exists():
            return json.loads(path.read_text())
        if self.calls >= self.max_calls:
            raise QuotaReached
        data = self._get(params)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return data

    def _get(self, params: dict, retries: int = 3) -> dict:
        url = API_URL + "?" + urllib.parse.urlencode({**params, "api-key": self.api_key})
        for attempt in range(retries + 1):
            wait = MIN_SECONDS_BETWEEN_CALLS - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            self.calls += 1
            try:
                with urllib.request.urlopen(url, timeout=30) as resp:
                    body = json.load(resp)["response"]
                if body.get("status") != "ok":
                    raise RuntimeError(f"Guardian API error: {body.get('message')}")
                return body
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                    time.sleep(2 ** (attempt + 1))
                    continue
                if e.code == 401:
                    raise SystemExit("Guardian API rejected the key (401). Check GUARDIAN_API_KEY.")
                raise
        raise RuntimeError("unreachable")


class QuotaReached(Exception):
    pass


# ---------- sampling ----------

def query_params(section: str, start: date, end: date, cfg: dict) -> dict:
    return {
        "section": section,
        "tag": cfg["tag"],
        "type": "article",
        "from-date": start.isoformat(),
        "to-date": end.isoformat(),
        "use-date": "published",
        "order-by": "oldest",
        "page-size": cfg["page_size"],
        "show-fields": "bodyText",
    }


def sample_month(client: GuardianClient, year: int, month: int, cfg: dict, seed: int) -> list[dict]:
    sections = cfg["sections"]
    per_section = math.ceil(cfg["articles_per_month"] / len(sections))
    rng = month_rng(seed, year, month)
    slots = month_slots(year, month, len(sections))
    rng.shuffle(slots)

    articles = []
    for section, (start, end) in zip(sections, slots):
        results = client.search(query_params(section, start, end, cfg))["results"]
        candidates = [a for r in results if (a := parse_result(r, cfg["min_words"], cfg["max_words"]))]
        articles += rng.sample(candidates, min(per_section, len(candidates)))
    return articles


def fetch(cfg: dict, api_key: str, out_path: Path, cache_dir: Path,
          start: str | None = None, end: str | None = None) -> list[dict]:
    """Fetch the sample for [start, end] (defaults to the config window) and write JSONL."""
    news_cfg = cfg["news"]
    months = month_range(start or cfg["window"]["start"], end or cfg["window"]["end"])
    client = GuardianClient(api_key, cache_dir, news_cfg["max_calls_per_run"])

    articles, seen, incomplete = [], set(), []
    for year, month in months:
        try:
            batch = sample_month(client, year, month, news_cfg, cfg["seed"])
        except QuotaReached:
            incomplete = [f"{y:04d}-{m:02d}" for y, m in months if (y, m) >= (year, month)]
            break
        for a in batch:
            if a["article_id"] not in seen:
                seen.add(a["article_id"])
                articles.append(a)
        print(f"{year:04d}-{month:02d}: {len(batch)} articles  (API calls so far: {client.calls})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for a in articles:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    print(f"Wrote {len(articles)} articles to {out_path}")
    if incomplete:
        print(f"Stopped at the per-run call limit. Rerun tomorrow to finish: {', '.join(incomplete)}")
    return articles
