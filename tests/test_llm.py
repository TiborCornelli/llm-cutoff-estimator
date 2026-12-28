import io
import urllib.error

import pytest

from cutoff_eval import llm


def ok(content="hi", cost=0.01):
    return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}], "usage": {"cost": cost}}


class Fake(llm.LLM):
    def __init__(self, *a, replies=(), **kw):
        super().__init__(*a, **kw)
        self.replies = list(replies)
        self.sent = 0

    def _send(self, body):
        self.sent += 1
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def http_error(code):
    return urllib.error.HTTPError("u", code, "err", {}, io.BytesIO(b"{}"))


def test_cache_makes_second_call_free(tmp_path):
    c = Fake(tmp_path, api_key="k", replies=[ok(cost=0.02)])
    msgs = [{"role": "user", "content": "q"}]
    first, second = c.chat("m", msgs), c.chat("m", msgs)
    assert first.text == second.text == "hi"
    assert (first.cached, second.cached) == (False, True)
    assert c.sent == 1 and c.spent == pytest.approx(0.02) and c.cached_calls == 1


def test_cache_key_depends_on_params(tmp_path):
    c = Fake(tmp_path, api_key="k", replies=[ok(), ok()])
    msgs = [{"role": "user", "content": "q"}]
    c.chat("m", msgs, temperature=0)
    c.chat("m", msgs, temperature=1)
    assert c.sent == 2


def test_retries_then_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    c = Fake(tmp_path, api_key="k", replies=[http_error(429), {"error": {"code": 502}}, ok()])
    assert c.chat("m", [{"role": "user", "content": "q"}]).text == "hi"
    assert c.sent == 3


def test_non_retryable_error_raises(tmp_path):
    c = Fake(tmp_path, api_key="k", replies=[http_error(400)])
    with pytest.raises(llm.LLMError):
        c.chat("m", [{"role": "user", "content": "q"}])


def test_missing_key_only_matters_for_uncached_calls(tmp_path):
    msgs = [{"role": "user", "content": "q"}]
    Fake(tmp_path, api_key="k", replies=[ok()]).chat("m", msgs)
    assert Fake(tmp_path, api_key=None).chat("m", msgs).cached
    with pytest.raises(llm.LLMError):
        Fake(tmp_path, api_key=None).chat("m", [{"role": "user", "content": "new"}])


def test_structured_output_body_and_parsing(tmp_path):
    body = llm.LLM.request_body("m", [], schema={"type": "object"}, temperature=None)
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["provider"] == {"require_parameters": True, "sort": "price"} and "temperature" not in body
    c = Fake(tmp_path, api_key="k", replies=[ok('```json\n{"a": 1}\n```')])
    assert c.chat("m", [{"role": "user", "content": "q"}], schema={"type": "object"}).data == {"a": 1}
    assert llm.parse_json("not json") is None


def test_catalog_never_keeps_cutoff_fields():
    m = {"id": "x", "pricing": {}, "knowledge_cutoff": "2025-01", "description": "..."}
    assert "knowledge_cutoff" not in llm.strip_model(m)


def test_call_params_only_supported():
    info = {"supported_parameters": ["max_tokens", "reasoning"], "reasoning": {"mandatory": True}}
    assert llm.call_params(info, temperature=0, reasoning_effort="low", max_tokens=10) == {
        "max_tokens": 10, "reasoning": {"effort": "low", "exclude": True}}
    # mandatory reasoning can't be switched off: use the lowest level instead
    assert llm.call_params(info, reasoning_effort="none")["reasoning"]["effort"] == "minimal"


def test_estimate_cost():
    info = {"pricing": {"prompt": "0.000001", "completion": "0.000002"}}
    assert llm.estimate_cost(info, 1000, 500) == pytest.approx(0.002)


def test_routing_preference_not_in_cache_key(tmp_path):
    c = llm.LLM(tmp_path)
    with_sort = llm.LLM.request_body("m", [], schema={"type": "object"})
    without = {**with_sort, "provider": {"require_parameters": True}}
    assert c._cache_path(with_sort) == c._cache_path(without)


def test_switches_to_fallback_key_when_out_of_credit(tmp_path):
    class Keys(llm.LLM):
        def _send(self, body):
            if self.api_key == "k1":
                raise http_error(402)
            return ok("from k2")
    c = Keys(tmp_path, api_key="k1", fallback_keys=("k2",))
    assert c.chat("m", [{"role": "user", "content": "q"}]).text == "from k2"
    assert c.api_key == "k2"


def test_stops_when_all_keys_out_of_credit(tmp_path):
    c = Fake(tmp_path, api_key="k1", replies=[http_error(402)])
    with pytest.raises(SystemExit, match="out of credit"):
        c.chat("m", [{"role": "user", "content": "q"}])


def test_is_out_of_credit():
    assert llm.is_out_of_credit(402, "")
    assert llm.is_out_of_credit(403, "Key limit exceeded")
    assert not llm.is_out_of_credit(403, "forbidden")
    assert not llm.is_out_of_credit(429, "rate limit")
