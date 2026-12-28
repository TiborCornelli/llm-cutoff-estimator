import json

import pytest

from cutoff_eval import evaluate, llm


@pytest.mark.parametrize("text,letter", [
    ("a", "a"), ("B", "b"), ("c)", "c"), ("(d)", "d"), ("b.", "b"), ("Answer: a", "a"),
    (" **C** ", "c"), ('{"answer": "d"}', "d"),
])
def test_parse_letter_accepts_harmless_variants(text, letter):
    assert evaluate.parse_letter(text) == letter


@pytest.mark.parametrize("text", ["e", "a or b", "I think it is b because...", "", "ab"])
def test_parse_letter_rejects_everything_else(text):
    assert evaluate.parse_letter(text) is None


def test_arrange_rotates_correct_option():
    for pos in range(4):
        opts = evaluate.arrange("X", ["w1", "w2", "w3"], pos)
        assert opts[evaluate.LETTERS[pos]] == "X"
        assert [v for v in opts.values() if v != "X"] == ["w1", "w2", "w3"]


class Scripted(llm.LLM):
    def __init__(self, *a, replies, **kw):
        super().__init__(*a, **kw)
        self.replies = list(replies)

    def _send(self, body):
        return {"choices": [{"message": {"content": self.replies.pop(0)}, "finish_reason": "stop"}],
                "usage": {"cost": 0}}


def test_ask_retries_once_then_scores_invalid(tmp_path):
    info = {"supported_parameters": []}
    c = Scripted(tmp_path / "1", api_key="k", replies=["hmm", "b"])
    assert evaluate.ask(c, "m", info, "sys", "q", {}) == ("b", "ok")
    c = Scripted(tmp_path / "2", api_key="k", replies=["hmm", "still no"])
    assert evaluate.ask(c, "m", info, "sys", "q", {}) == (None, "invalid")


def test_ask_uses_structured_output_when_supported(tmp_path):
    info = {"supported_parameters": ["structured_outputs"]}
    c = Scripted(tmp_path, api_key="k", replies=[json.dumps({"answer": "c"})])
    assert evaluate.ask(c, "m", info, "sys", "q", {}) == ("c", "ok")
