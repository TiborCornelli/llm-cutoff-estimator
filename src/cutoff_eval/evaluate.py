"""Component 3, shared parts: ask one multiple-choice question and parse the letter.

Used by the guessability filter now and by model evaluation later, so both
query models in exactly the same way.
"""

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
