import json
from collections import Counter

import pytest

from cutoff_eval import goldens, llm

WINDOW = ("2024-01", "2024-12")
ARTICLE = {"article_id": "world/2024/mar/10/x", "published_at": "2024-03-10T09:00:00Z", "section": "world",
           "headline": "H", "text": "T", "url": "https://example.org/x"}


def gen(event_date="2024-03-09", fact="Acme appointed Jane Doe as chief executive", correct="Jane Doe"):
    return {"skip": False, "skip_reason": "", "event_date": event_date, "fact": fact,
            "questions": [{"formulation": f, "question": f"{f} question?", "correct": correct,
                           "wrong": ["John Roe", "Ann Poe", "Max Moe"]} for f in goldens.FORMULATIONS]}


# ---------- checks ----------

def test_check_accepts_valid():
    assert goldens.check(gen(), ARTICLE, WINDOW) is None


@pytest.mark.parametrize("g,fragment", [
    (None, "invalid JSON"),
    ({**gen(), "skip": True, "skip_reason": "opinion"}, "skipped"),
    (gen(event_date="2023-12-31"), "outside window"),
    (gen(event_date="2024-03-15"), "after publication"),
    (gen(event_date="March 2024"), "bad event_date"),
    ({**gen(), "questions": gen()["questions"][:2]}, "exactly one"),
    (gen(correct="John Roe"), "duplicate"),
])
def test_check_rejects(g, fragment):
    assert fragment in goldens.check(g, ARTICLE, WINDOW)


def test_check_rejects_wrong_option_count():
    g = gen()
    g["questions"][1]["wrong"] = ["a", "b"]
    assert "exactly 3 wrong" in goldens.check(g, ARTICLE, WINDOW)


# ---------- dedupe ----------

def fact(fid, event_date, text, correct="Jane Doe"):
    return {"fact_id": fid, "event_date": event_date, "fact": text,
            "questions": [{"formulation": "direct", "correct": correct}]}


def test_dedupe_drops_near_duplicates_close_in_time():
    facts = [fact("a", "2024-03-01", "Acme appointed Jane Doe as chief executive officer"),
             fact("b", "2024-03-03", "Jane Doe appointed chief executive officer of Acme"),
             fact("c", "2024-09-01", "Jane Doe appointed chief executive officer of Acme"),  # far apart
             fact("d", "2024-03-02", "Flooding closed the main railway line in Cumbria", "Cumbria")]
    kept, dropped = goldens.dedupe(facts)
    assert [f["fact_id"] for f in kept] == ["a", "c", "d"]
    assert dropped[0]["duplicate_of"] == "a"


# ---------- shuffling ----------

def make_facts(n):
    return [{**gen(event_date=f"2024-03-{i % 28 + 1:02d}"), "fact_id": f"f{i:03d}", "section": "world",
             "source_url": "u"} for i in range(n)]


def test_to_goldens_balanced_correct_and_deterministic():
    facts = make_facts(13)  # 39 questions
    rows = goldens.to_goldens(facts, seed=7, generator_model="m")
    assert len(rows) == 39
    counts = Counter(r["correct"] for r in rows)
    assert set(counts) == set("abcd") and max(counts.values()) - min(counts.values()) <= 1
    for r in rows:
        assert r["options"][r["correct"]] == "Jane Doe"
        assert sorted(r["options"].values()) == sorted(["Jane Doe", "John Roe", "Ann Poe", "Max Moe"])
    assert rows == goldens.to_goldens(facts, seed=7, generator_model="m")
    assert rows != goldens.to_goldens(facts, seed=8, generator_model="m")
    assert set(rows[0]) == {"question_id", "fact_id", "event_date", "section", "source_url", "formulation",
                            "question", "options", "correct", "generator_model"}


# ---------- full pipeline with a fake LLM ----------

CATALOG = {"vendor/gen": {"id": "vendor/gen", "pricing": {"prompt": "0.000001", "completion": "0.000004"},
                          "supported_parameters": ["structured_outputs", "response_format", "temperature",
                                                   "max_tokens", "reasoning"]}}
CFG = {"seed": 1, "evaluation": {"reasoning_effort": "none", "max_tokens": 50}, "window": {"start": "2024-01", "end": "2024-12"},
       "llm": {"workers": 4, "max_cost_without_asking": 5.0},
       "goldens": {"generator": {"model": "vendor/gen", "reasoning_effort": "low"},
                   "reviewer": {"model": None, "reasoning_effort": None}, "filter": {"model": None},
                   "formulations": list(goldens.FORMULATIONS),
                   "generate_max_tokens": 1000, "review_max_tokens": 500, "facts_per_month": 20,
                   "review_sample_size": 2}}


FAKE_FACTS = {"alpha": "Acme appointed Jane Doe as chief executive",
              "beta": "Flooding closed the main railway line in Cumbria",
              "gamma": "Parliament passed the new housing bill after a late vote",
              "rejected": "A minor detail nobody remembers"}


class FakeLLM(llm.LLM):
    """Generation depends on the article; review rejects one article."""

    def _send(self, body):
        user = body["messages"][1]["content"]
        if body["messages"][0]["content"].startswith("You check"):
            out = {"verdict": "reject" if "Headline: rejected" in user else "pass", "reason": "ok"}
        elif "Headline: opinion" in user:
            out = {"skip": True, "skip_reason": "opinion", "event_date": "", "fact": "", "questions": []}
        else:
            head = user.split("Headline: ")[1].split("\n")[0]
            out = gen(fact=FAKE_FACTS[head], correct=f"Answer {head}")
        return {"choices": [{"message": {"content": json.dumps(out)}, "finish_reason": "stop"}],
                "usage": {"cost": 0.001}}


def test_build_end_to_end(tmp_path):
    heads = ["alpha", "beta", "opinion", "rejected", "gamma"]
    articles = [{**ARTICLE, "article_id": f"id/{h}", "headline": h, "url": f"u/{h}"} for h in heads]
    client = FakeLLM(tmp_path / "cache", api_key="k")
    rows = goldens.build(CFG, client, CATALOG, articles, tmp_path)

    assert {r["fact_id"] for r in rows} == {goldens.fact_id(f"id/{h}") for h in ("alpha", "beta", "gamma")}
    assert len(rows) == 9
    log = [json.loads(l) for l in open(tmp_path / "generation_log.jsonl")]
    assert Counter(r["status"] for r in log) == {"kept": 3, "rejected_check": 1, "rejected_review": 1}
    assert "Review sample: 2 of 3" in (tmp_path / "review_sample.md").read_text()

    # Second run is served entirely from cache, without a key.
    again = FakeLLM(tmp_path / "cache", api_key=None)
    assert goldens.build(CFG, again, CATALOG, articles, tmp_path) == rows
    assert again.spent == 0 and again.cached_calls == again.calls


def test_build_requires_generator_model(tmp_path):
    cfg = {**CFG, "goldens": {**CFG["goldens"], "generator": {"model": None}}}
    with pytest.raises(SystemExit, match="generator.model"):
        goldens.build(cfg, FakeLLM(tmp_path, api_key="k"), CATALOG, [ARTICLE], tmp_path)


def test_option_in_question_catches_mechanical_leaks():
    f = goldens.option_in_question
    assert f("Arsenal drew 0-0 with Manchester City; which team was at home?",
             ["Manchester City", "Arsenal", "Chelsea", "Liverpool"]) == "Manchester City"
    assert f("After 42 GW were added, what was total capacity?", ["85 GW", "42 GW", "130 GW", "60 GW"]) == "42 GW"
    assert f("Who was appointed CEO of Acme in March 2025?", ["Jane Doe", "John Roe", "Ann Poe", "Max Moe"]) is None
    assert f("Which UK body fined Google?", ["UK", "EU", "US", "UN"]) is None  # too short to judge


def test_cap_per_month_is_random_but_deterministic():
    facts = [{"fact_id": f"f{i:02d}", "event_date": f"2024-0{1 + i % 2}-10"} for i in range(10)]
    kept, over = goldens.cap_per_month(facts, cap=3, seed=1)
    assert Counter(f["event_date"][:7] for f in kept) == {"2024-01": 3, "2024-02": 3}
    assert len(over) == 4
    assert kept == goldens.cap_per_month(list(reversed(facts)), cap=3, seed=1)[0]


def test_check_rejects_placeholder_options():
    g = gen()
    g["questions"][0]["correct"], g["questions"][0]["wrong"] = "A", ["B", "C", "D"]
    assert "placeholder" in goldens.check(g, ARTICLE, WINDOW)


# ---------- guessability filter ----------

def test_leak_reason():
    assert goldens.leak_reason([1], 3) is None
    assert goldens.leak_reason([2, 0, 1], 3) is None
    assert goldens.leak_reason([3], 3)
    assert goldens.leak_reason([0, 4, 1], 3)


def test_single_formulation():
    g = gen()
    assert [q["formulation"] for q in goldens.select_questions(g, ["direct"])["questions"]] == ["direct"]
    only_direct = {**g, "questions": g["questions"][:1]}
    assert goldens.check(only_direct, ARTICLE, WINDOW, ["direct"]) is None
    assert "exactly one" in goldens.check(only_direct, ARTICLE, WINDOW)  # all three required by default


def test_filter_model_must_predate_window():
    from datetime import datetime
    cat = {"old": {"id": "old", "created": datetime(2023, 12, 1).timestamp()},
           "new": {"id": "new", "created": datetime(2024, 1, 5).timestamp()}}
    cfg = {**CFG, "goldens": {**CFG["goldens"], "filter": {"model": "old"}}}
    assert goldens.filter_model_info(cfg, cat)[0] == "old"
    cfg["goldens"]["filter"] = {"model": "new"}
    with pytest.raises(SystemExit, match="not before the window start"):
        goldens.filter_model_info(cfg, cat)


class KnowsAlpha(FakeLLM):
    """As FakeLLM, plus a filter model that always answers the 'alpha' questions correctly."""

    def _send(self, body):
        sys = body["messages"][0]["content"]
        if sys.startswith("Answer the") or sys.startswith("Below are"):
            user = body["messages"][1]["content"]
            lines = [l for l in user.splitlines() if l[:2] in ("a)", "b)", "c)", "d)")]
            letter = next((l[0] for l in lines if "Answer alpha" in l), "a")
            return {"choices": [{"message": {"content": json.dumps({"answer": letter})}, "finish_reason": "stop"}],
                    "usage": {"cost": 0}}
        return super()._send(body)


def test_build_drops_leaky_facts(tmp_path):
    from datetime import datetime
    cat = {**CATALOG, "old/model": {"id": "old/model", "created": datetime(2023, 6, 1).timestamp(),
                                    "pricing": {"prompt": "0", "completion": "0"},
                                    "supported_parameters": ["structured_outputs"]}}
    cfg = {**CFG, "goldens": {**CFG["goldens"], "filter": {"model": "old/model", "drop_at_correct": 3},
                              "formulations": ["direct"]}}
    heads = ["alpha", "beta", "gamma"]
    articles = [{**ARTICLE, "article_id": f"id/{h}", "headline": h, "url": f"u/{h}"} for h in heads]
    rows = goldens.build(cfg, KnowsAlpha(tmp_path / "cache", api_key="k"), cat, articles, tmp_path)
    assert {r["fact_id"] for r in rows} == {goldens.fact_id("id/beta"), goldens.fact_id("id/gamma")}
    assert {r["formulation"] for r in rows} == {"direct"}
    log = [json.loads(l) for l in open(tmp_path / "generation_log.jsonl")]
    assert [r["headline"] for r in log if r["status"] == "leaky"] == ["alpha"]
