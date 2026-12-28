"""Component 2: turn articles into reviewed, shuffled multiple-choice goldens.

Steps: generate (LLM) -> keep the configured formulations -> check in code -> review (LLM, separate call)
-> deduplicate -> guessability filter (model released before the window)
-> cap per month -> shuffle options -> write.
"""

import hashlib
import json
import math
import random
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

from . import evaluate
from . import llm as llm_mod
from .config import ROOT
from .news import month_range, parse_month

FORMULATIONS = ("direct", "paraphrase", "reversed")
LETTERS = "abcd"

GENERATE_SCHEMA = {
    "type": "object",
    "properties": {
        "skip": {"type": "boolean"},
        "skip_reason": {"type": "string"},
        "event_date": {"type": "string", "description": "YYYY-MM-DD"},
        "fact": {"type": "string"},
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "formulation": {"type": "string", "enum": list(FORMULATIONS)},
                    "question": {"type": "string"},
                    "correct": {"type": "string"},
                    "wrong": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["formulation", "question", "correct", "wrong"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["skip", "skip_reason", "event_date", "fact", "questions"],
    "additionalProperties": False,
}

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "reject"]},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
    "additionalProperties": False,
}


# ---------- prompts ----------

def load_prompt(name: str) -> str:
    return (ROOT / "prompts" / f"{name}.md").read_text().strip()


def article_block(a: dict) -> str:
    return (f"Published: {a['published_at'][:10]}\nSection: {a['section']}\n"
            f"Headline: {a['headline']}\n\n{a['text']}")


def generate_messages(a: dict) -> list[dict]:
    return [{"role": "system", "content": load_prompt("generate")},
            {"role": "user", "content": article_block(a)}]


def review_messages(a: dict, gen: dict) -> list[dict]:
    lines = [f"Event date: {gen['event_date']}", ""]
    for q in gen["questions"]:
        lines += [f"[{q['formulation']}] {q['question']}",
                  f"  correct: {q['correct']}",
                  *[f"  wrong: {w}" for w in q["wrong"]], ""]
    content = f"ARTICLE\n{article_block(a)}\n\nQUESTIONS\n" + "\n".join(lines)
    return [{"role": "system", "content": load_prompt("review")},
            {"role": "user", "content": content}]


# ---------- checks in code ----------

def parse_date(s: str) -> date | None:
    try:
        return date.fromisoformat(s)
    except (TypeError, ValueError):
        return None


def select_questions(gen: dict, formulations: list[str]) -> dict:
    """Keep only the configured formulations (the generator always writes all three)."""
    qs = [next((q for q in gen.get("questions") or [] if q.get("formulation") == f), None) for f in formulations]
    return {**gen, "questions": [q for q in qs if q]}


def check(gen: dict | None, article: dict, window: tuple[str, str],
          formulations: list[str] = list(FORMULATIONS)) -> str | None:
    """Return a rejection reason, or None if the generated fact is usable."""
    if not gen:
        return "invalid JSON"
    if gen.get("skip"):
        return f"skipped: {gen.get('skip_reason', '')}".strip()
    d = parse_date(gen.get("event_date"))
    if not d:
        return f"bad event_date {gen.get('event_date')!r}"
    months = month_range(*window)
    if (d.year, d.month) < months[0] or (d.year, d.month) > months[-1]:
        return f"event {d} outside window"
    published = date.fromisoformat(article["published_at"][:10])
    if d > published + timedelta(days=1):  # +1 day: time zones
        return f"event {d} after publication {published}"
    labels = [q.get("formulation") for q in gen.get("questions") or []]
    if any(labels.count(f) != 1 for f in formulations):
        return f"needs exactly one question per formulation {formulations}"
    for q in select_questions(gen, formulations)["questions"]:
        options = [q.get("correct", "")] + list(q.get("wrong") or [])
        if not q.get("question", "").strip() or len(options) != 4:
            return f"{q.get('formulation')}: needs a question and exactly 3 wrong options"
        normalized = {o.strip().lower() for o in options}
        if "" in normalized or len(normalized) != 4:
            return f"{q.get('formulation')}: empty or duplicate options"
        if any(len(o.strip()) < 2 for o in options):
            return f"{q.get('formulation')}: placeholder options (single characters)"
        leaked = option_in_question(q["question"], options)
        if leaked:
            return f"{q.get('formulation')}: option {leaked!r} appears in the question"
    return None


def option_in_question(question: str, options: list[str]) -> str | None:
    """An option repeated in its own question either gives the answer away or is
    easy to eliminate (e.g. both teams named, a number already stated)."""
    text = " " + re.sub(r"[^a-z0-9]+", " ", question.lower()) + " "
    for o in options:
        norm = re.sub(r"[^a-z0-9]+", " ", o.lower()).strip()
        if len(norm) >= 3 and f" {norm} " in text:
            return o
    return None


# ---------- deduplication ----------

STOPWORDS = set("the and for with that this from was were has have had its his her their they will who what "
                "which when where into over after before than about more most also been being are not but".split())


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOPWORDS}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def dedupe(facts: list[dict], threshold: float = 0.5, max_days: int = 31) -> tuple[list[dict], list[dict]]:
    """Keep the first of near-identical facts (similar wording and close in time)."""
    kept, dropped = [], []
    for f in facts:
        words = content_words(f["fact"] + " " + f["questions"][0]["correct"])
        d = date.fromisoformat(f["event_date"])
        dup = next((k for k in kept if abs((date.fromisoformat(k["event_date"]) - d).days) <= max_days
                    and jaccard(words, k["_words"]) >= threshold), None)
        if dup:
            dropped.append({**f, "duplicate_of": dup["fact_id"]})
        else:
            kept.append({**f, "_words": words})
    return [{k: v for k, v in f.items() if k != "_words"} for f in kept], dropped


# ---------- guessability filter ----------

def filter_model_info(cfg: dict, catalog: dict) -> tuple[str, dict] | None:
    """The filter model must provably predate the window: OpenRouter's listing date
    can only be later than the release date, so we check the listing date."""
    model = (cfg["goldens"].get("filter") or {}).get("model")
    if not model:
        return None
    info = llm_mod.model_info(catalog, model)
    y, m = parse_month(cfg["window"]["start"])
    listed = datetime.fromtimestamp(info.get("created", 0)).date() if info.get("created") else None
    if listed is None or listed >= date(y, m, 1):
        raise SystemExit(f"Filter model {model} was listed {listed}, not before the window start {y}-{m:02d}.")
    return model, info


def leak_test(client: llm_mod.LLM, model: str, info: dict, params: dict, fact: dict) -> list[int]:
    """Ask every question 4 times, with the correct option once at each of a-d
    (this cancels letter preferences). Returns the number correct per question."""
    prompt = evaluate.load_prompt("answer")
    counts = []
    for q in fact["questions"]:
        correct = 0
        for pos in range(4):
            options = evaluate.arrange(q["correct"], q["wrong"], pos)
            letter, _ = evaluate.ask(client, model, info, prompt, evaluate.format_question(q["question"], options), params)
            correct += letter == LETTERS[pos]
        counts.append(correct)
    return counts


def leak_reason(counts: list[int], drop_at: int) -> str | None:
    """Leaky if any question is answered right in at least `drop_at` of its 4 orders.
    Pure guessing reaches 3 of 4 only ~5% of the time."""
    if max(counts) >= drop_at:
        return f"filter model answered {counts} of 4 correctly without knowing the event"
    return None


# ---------- cap per month ----------

def cap_per_month(facts: list[dict], cap: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Keep at most `cap` facts per event month, chosen at random (not 'best'),
    so every month contributes the same and selection never depends on the date."""
    by_month: dict[str, list[dict]] = {}
    for f in sorted(facts, key=lambda f: f["fact_id"]):
        by_month.setdefault(f["event_date"][:7], []).append(f)
    kept, over = [], []
    for month, group in sorted(by_month.items()):
        chosen = set(f["fact_id"] for f in random.Random(f"{seed}-{month}").sample(group, min(cap, len(group))))
        for f in group:
            (kept if f["fact_id"] in chosen else over).append(f)
    return sorted(kept, key=lambda f: (f["event_date"], f["fact_id"])), over


# ---------- option shuffling ----------

def fact_id(article_id: str) -> str:
    return "f_" + hashlib.sha1(article_id.encode()).hexdigest()[:10]


def to_goldens(facts: list[dict], seed: int, generator_model: str) -> list[dict]:
    """One row per question. Correct letters are balanced across a-d (within 1) and
    shuffled with a fixed seed; wrong options are shuffled per question."""
    order = {f: i for i, f in enumerate(FORMULATIONS)}
    questions = sorted(((f, q) for f in facts for q in f["questions"]),
                       key=lambda fq: (fq[0]["event_date"], fq[0]["fact_id"], order[fq[1]["formulation"]]))
    letters = list((LETTERS * math.ceil(len(questions) / 4))[: len(questions)])
    random.Random(seed).shuffle(letters)

    rows = []
    for (f, q), correct in zip(questions, letters):
        qid = f"{f['fact_id']}_{q['formulation']}"
        wrong = list(q["wrong"])
        random.Random(f"{seed}-{qid}").shuffle(wrong)
        others = iter(wrong)
        options = {letter: (q["correct"] if letter == correct else next(others)) for letter in LETTERS}
        rows.append({
            "question_id": qid, "fact_id": f["fact_id"], "event_date": f["event_date"],
            "section": f["section"], "source_url": f["source_url"], "formulation": q["formulation"],
            "question": q["question"], "options": options, "correct": correct,
            "generator_model": generator_model,
        })
    return rows


# ---------- pipeline ----------

def _role(cfg: dict, role: str) -> tuple[str, str | None]:
    g = cfg["goldens"]
    spec = g.get(role) or {}
    model = spec.get("model") or (g["generator"].get("model") if role == "reviewer" else None)
    if not model:
        raise SystemExit(f"Set goldens.{role}.model in config.yaml (an OpenRouter model id).")
    return model, spec.get("reasoning_effort") or g["generator"].get("reasoning_effort")


def build(cfg: dict, client: llm_mod.LLM, catalog: dict, articles: list[dict], out_dir: Path,
          assume_yes: bool = False) -> list[dict]:
    g = cfg["goldens"]
    window = (cfg["window"]["start"], cfg["window"]["end"])
    gen_model, gen_effort = _role(cfg, "generator")
    rev_model, rev_effort = _role(cfg, "reviewer")
    gen_info, rev_info = llm_mod.model_info(catalog, gen_model), llm_mod.model_info(catalog, rev_model)
    llm_mod.require_structured_output(gen_info)
    llm_mod.require_structured_output(rev_info)
    gen_params = llm_mod.call_params(gen_info, temperature=0, reasoning_effort=gen_effort,
                                     max_tokens=g["generate_max_tokens"])
    rev_params = llm_mod.call_params(rev_info, temperature=0, reasoning_effort=rev_effort,
                                     max_tokens=g["review_max_tokens"])

    # Cost estimate for uncached generation calls, plus a review call for each (upper bound).
    todo = [a for a in articles
            if not client.is_cached(client.request_body(gen_model, generate_messages(a), GENERATE_SCHEMA, **gen_params))]
    prompt_tokens = sum(llm_mod.approx_tokens(m["content"]) for a in todo for m in generate_messages(a))
    estimate = (llm_mod.estimate_cost(gen_info, prompt_tokens, len(todo) * g["generate_max_tokens"] // 2)
                + llm_mod.estimate_cost(rev_info, prompt_tokens + len(todo) * 400, len(todo) * g["review_max_tokens"] // 2))
    print(f"{len(articles)} articles, {len(todo)} not generated yet. Generator: {gen_model}, reviewer: {rev_model}")
    llm_mod.confirm_cost(estimate, cfg["llm"]["max_cost_without_asking"], assume_yes)

    def run(fn, items):
        with ThreadPoolExecutor(cfg["llm"]["workers"]) as pool:
            return list(pool.map(fn, items))

    def generate(a):
        try:
            return client.chat(gen_model, generate_messages(a), GENERATE_SCHEMA, **gen_params).data
        except llm_mod.LLMError as e:
            return {"skip": True, "skip_reason": f"API error: {e}"}

    log = []  # one record per article: what happened to it
    candidates = []
    forms = g["formulations"]
    for a, gen in zip(articles, run(generate, articles)):
        reason = check(gen, a, window, forms)
        if not reason:
            gen = select_questions(gen, forms)
        rec = {"article_id": a["article_id"], "headline": a["headline"], "fact_id": fact_id(a["article_id"]),
               "section": a["section"], "source_url": a["url"], "generation": gen}
        if reason:
            log.append({**rec, "status": "rejected_check", "reason": reason})
        else:
            candidates.append((a, gen, rec))

    def review(item):
        a, gen, _ = item
        try:
            return client.chat(rev_model, review_messages(a, gen), REVIEW_SCHEMA, **rev_params).data
        except llm_mod.LLMError as e:
            return {"verdict": "reject", "reason": f"API error: {e}"}

    facts = []
    for (a, gen, rec), verdict in zip(candidates, run(review, candidates)):
        verdict = verdict or {"verdict": "reject", "reason": "invalid review JSON"}
        if verdict.get("verdict") == "pass":
            rec = {k: v for k, v in rec.items() if k != "generation"}
            facts.append({**rec, "event_date": gen["event_date"], "fact": gen["fact"],
                          "questions": gen["questions"], "review_reason": verdict.get("reason", "")})
        else:
            log.append({**rec, "status": "rejected_review", "reason": verdict.get("reason", "")})

    facts.sort(key=lambda f: (f["event_date"], f["fact_id"]))
    facts, duplicates = dedupe(facts)
    log += [{**d, "status": "duplicate", "reason": f"duplicate of {d['duplicate_of']}"} for d in duplicates]

    filt = filter_model_info(cfg, catalog)
    if filt:
        f_model, f_info = filt
        f_params = llm_mod.call_params(f_info, temperature=0, reasoning_effort=cfg["evaluation"]["reasoning_effort"],
                                       max_tokens=cfg["evaluation"]["max_tokens"])
        calls = len(facts) * len(g["formulations"]) * 4
        f_estimate = llm_mod.estimate_cost(f_info, calls * 200, calls * 10)  # ~200 tokens in, ~10 out per call
        print(f"Guessability filter: {f_model}, {len(facts)} facts, up to {calls} calls (cached ones are free)")
        llm_mod.confirm_cost(f_estimate, cfg["llm"]["max_cost_without_asking"], assume_yes)
        results = run(lambda f: leak_test(client, f_model, f_info, f_params, f), facts)
        passed = []
        for f, res in zip(facts, results):
            reason = leak_reason(res, g["filter"]["drop_at_correct"])
            if reason:
                log.append({**f, "status": "leaky", "reason": reason, "filter": res})
            else:
                passed.append({**f, "filter": res})
        facts = passed
    else:
        print("Guessability filter skipped: goldens.filter.model is not set.")

    facts, over = cap_per_month(facts, g["facts_per_month"], cfg["seed"])
    log += [{**f, "status": "over_cap", "reason": f"month already has {g['facts_per_month']} facts"} for f in over]
    log += [{**f, "status": "kept"} for f in facts]

    goldens = to_goldens(facts, cfg["seed"], gen_model)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "goldens.jsonl", goldens)
    write_jsonl(out_dir / "generation_log.jsonl", log)
    write_review_sample(out_dir / "review_sample.md", facts, log, goldens, g["review_sample_size"], cfg["seed"])

    counts = {}
    for r in log:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    balance = {l: sum(r["correct"] == l for r in goldens) for l in LETTERS}
    print(f"Articles: {counts}")
    print(f"Goldens: {len(facts)} facts, {len(goldens)} questions, correct letters {balance}")
    if filt and facts:
        share = sum(sum(f["filter"]) for f in facts) / (4 * sum(len(f["filter"]) for f in facts))
        leaky = sum(r["status"] == "leaky" for r in log)
        print(f"Filter: {leaky} facts dropped as leaky; accuracy on kept facts {share:.0%} (chance 25%)")
    print(f"LLM calls: {client.calls} ({client.cached_calls} cached), spent ${client.spent:.4f}")
    return goldens


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_review_sample(path: Path, facts: list[dict], log: list[dict], goldens: list[dict],
                        n: int, seed: int) -> None:
    """A human-readable sample for checking question quality (milestone 1)."""
    rng = random.Random(seed)
    sample = sorted(rng.sample(facts, min(n, len(facts))), key=lambda f: f["event_date"])
    by_q = {r["question_id"]: r for r in goldens}
    out = [f"# Review sample: {len(sample)} of {len(facts)} kept facts", "",
           "For each fact: is it a real, notable event? Is exactly one option correct? "
           "Are the wrong options plausible? Could the answer be guessed?", ""]
    for i, f in enumerate(sample, 1):
        out += [f"## {i}. {f['fact']}", "",
                f"{f['event_date']} · {f['section']} · [source]({f['source_url']}) · `{f['fact_id']}`", ""]
        for form in [q["formulation"] for q in f["questions"]]:
            r = by_q[f"{f['fact_id']}_{form}"]
            out.append(f"**{form}:** {r['question']}")
            out += [f"- {'**' + l + ') ' + o + '** ✓' if l == r['correct'] else l + ') ' + o}"
                    for l, o in r["options"].items()]
            out.append("")
    rejected = [r for r in log if r["status"] in ("rejected_review", "rejected_check")]
    if rejected:
        out += ["## Dropped articles (sample)", "", "So you can judge whether the filters are too strict.", ""]
        for r in rng.sample(rejected, min(10, len(rejected))):
            out.append(f"- *{r['status']}*: {r['headline']} → {r['reason']}")
    path.write_text("\n".join(out) + "\n")
