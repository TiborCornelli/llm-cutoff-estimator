"""Component 3, shared parts: ask one multiple-choice question and parse the letter.

Used by the guessability filter now and by model evaluation later, so both
query models in exactly the same way.
"""

import json
import re

from . import llm as llm_mod
from .config import ROOT

LETTERS = "abcd"
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": list(LETTERS)}},
    "required": ["answer"],
    "additionalProperties": False,
}
RETRY_NUDGE = "Reply with one letter only: a, b, c or d."


def load_prompt(name: str) -> str:
    return (ROOT / "prompts" / f"{name}.md").read_text().strip()


def parse_letter(text: str) -> str | None:
    """Accept harmless variants ('b', 'B', 'b)', '(c)', 'd.', 'Answer: a'); reject anything else."""
    t = text.strip().lower().strip("*` ")
    m = re.fullmatch(r"(?:(?:answer|option)\s*[:\-]?\s*)?[\(\[]?([abcd])[\)\]\.:]?", t)
    if m:
        return m.group(1)
    data = llm_mod.parse_json(text)  # a JSON reply like {"answer": "b"}
    if isinstance(data, dict) and str(data.get("answer", "")).lower() in LETTERS:
        return str(data["answer"]).lower()
    return None


def format_question(question: str, options: dict[str, str]) -> str:
    return question.strip() + "\n\n" + format_options(options)


def format_options(options: dict[str, str]) -> str:
    return "\n".join(f"{l}) {options[l]}" for l in LETTERS)


def arrange(correct: str, wrong: list[str], position: int) -> dict[str, str]:
    """Options with the correct one at LETTERS[position]; wrong ones keep their order."""
    others = iter(wrong)
    return {l: (correct if i == position else next(others)) for i, l in enumerate(LETTERS)}


def ask(client: llm_mod.LLM, model: str, info: dict, system: str, user: str, params: dict) -> tuple[str | None, str]:
    """One question, one call (plus one retry if the reply is invalid).
    Returns (letter or None, status) with status 'ok', 'invalid' or 'refusal'."""
    structured = "structured_outputs" in info.get("supported_parameters", [])
    schema = ANSWER_SCHEMA if structured else None
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    reply = None
    for attempt in range(2):
        try:
            reply = client.chat(model, messages, schema, **params)
        except llm_mod.LLMError:
            reply = None
        if reply is not None:
            letter = parse_letter(reply.text)
            if letter:
                return letter, "ok"
        messages = messages + [{"role": "assistant", "content": reply.text if reply else ""},
                               {"role": "user", "content": RETRY_NUDGE}]
    if reply is not None and reply.finish_reason == "content_filter":
        return None, "refusal"
    return None, "invalid"


# ---------- evaluating a model on the goldens ----------

def results_dir(model: str):
    return ROOT / "results" / model.replace("/", "__")


def run_model(cfg: dict, client: llm_mod.LLM, catalog: dict, model: str, goldens: list[dict],
              assume_yes: bool = False) -> list[dict]:
    """Ask every golden question once (one call per question, never batched).
    Same prompt and settings for every model; no date or cutoff is mentioned."""
    from concurrent.futures import ThreadPoolExecutor

    info = llm_mod.model_info(catalog, model)
    params = llm_mod.call_params(info, temperature=0, reasoning_effort=cfg["evaluation"]["reasoning_effort"],
                                 max_tokens=cfg["evaluation"]["max_tokens"])
    prompt = load_prompt("answer")
    structured = "structured_outputs" in info.get("supported_parameters", [])

    def messages(r):
        return [{"role": "system", "content": prompt},
                {"role": "user", "content": format_question(r["question"], r["options"])}]

    todo = [r for r in goldens if not client.is_cached(
        client.request_body(model, messages(r), ANSWER_SCHEMA if structured else None, **params))]
    out_tokens = 400 if (info.get("reasoning") or {}).get("mandatory") else 20
    estimate = llm_mod.estimate_cost(info, len(todo) * 200, len(todo) * out_tokens)
    print(f"{model}: {len(goldens)} questions, {len(todo)} not asked yet")
    llm_mod.confirm_cost(estimate, cfg["llm"]["max_cost_without_asking"], assume_yes)

    def one(r):
        letter, status = ask(client, model, info, prompt, format_question(r["question"], r["options"]), params)
        return {"question_id": r["question_id"], "fact_id": r["fact_id"], "event_date": r["event_date"],
                "formulation": r["formulation"], "answer": letter, "status": status,
                "correct": letter == r["correct"]}

    with ThreadPoolExecutor(cfg["llm"]["workers"]) as pool:
        answers = list(pool.map(one, goldens))

    out = results_dir(model)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "answers.jsonl", "w") as f:
        for a in answers:
            f.write(json.dumps(a) + "\n")
    invalid = sum(a["status"] != "ok" for a in answers)
    acc = sum(a["correct"] for a in answers) / len(answers)
    print(f"accuracy {acc:.1%}, invalid/refusal {invalid}, spent ${client.spent:.4f}")
    return answers
