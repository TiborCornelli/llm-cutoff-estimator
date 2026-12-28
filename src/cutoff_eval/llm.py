"""One thin OpenRouter client: disk cache, retries, cost tracking and cost estimates.

Every request body is hashed; the response is stored under that hash, so reruns
are free and a crashed run resumes where it stopped. The API key is only needed
for calls that are not cached yet.
"""

import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

API = "https://openrouter.ai/api/v1"
RETRY_CODES = {408, 429, 500, 502, 503, 504}
# Fields kept from the public model list. Deliberately NOT kept: anything about
# knowledge cutoffs (blind protocol: the estimator must never see reported cutoffs).
CATALOG_FIELDS = ("id", "name", "created", "context_length", "pricing", "supported_parameters", "reasoning")


@dataclass
class Reply:
    text: str
    data: dict | None      # parsed JSON for structured-output calls
    cost: float            # USD as reported by OpenRouter (0 when served from cache)
    cached: bool
    finish_reason: str


class LLMError(Exception):
    pass


class LLM:
    def __init__(self, cache_dir: Path, api_key: str | None = None, max_retries: int = 4,
                 fallback_keys: tuple[str, ...] = ()):
        self.cache_dir = cache_dir
        self.api_key = api_key
        self.fallback_keys = [k for k in fallback_keys if k]  # used in order when a key runs out of credit
        self.max_retries = max_retries
        self.spent = 0.0
        self.calls = 0
        self.cached_calls = 0
        self._lock = threading.Lock()

    # ----- requests -----

    @staticmethod
    def request_body(model: str, messages: list[dict], schema: dict | None = None, **params) -> dict:
        body = {"model": model, "messages": messages, **{k: v for k, v in params.items() if v is not None}}
        if schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "output", "strict": True, "schema": schema}}
            # route only to providers that honour every parameter (structured output in particular)
            body["provider"] = {"require_parameters": True}
        # cheapest host first: the same model is served by many providers at very different prices
        body["provider"] = {**body.get("provider", {}), "sort": "price"}
        return body

    @staticmethod
    def _cache_key(body: dict) -> dict:
        """Routing preferences don't change what is asked, so they stay out of the key."""
        provider = {k: v for k, v in body.get("provider", {}).items() if k != "sort"}
        key = {k: v for k, v in body.items() if k != "provider"}
        return {**key, "provider": provider} if provider else key

    def _cache_path(self, body: dict) -> Path:
        digest = hashlib.sha256(json.dumps(self._cache_key(body), sort_keys=True).encode()).hexdigest()
        return self.cache_dir / digest[:2] / f"{digest}.json"

    def is_cached(self, body: dict) -> bool:
        return self._cache_path(body).exists()

    def chat(self, model: str, messages: list[dict], schema: dict | None = None, **params) -> Reply:
        body = self.request_body(model, messages, schema, **params)
        path = self._cache_path(body)
        cached = path.exists()
        if cached:
            resp = json.loads(path.read_text())
        else:
            resp = self._post(body)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(resp))

        choice = resp["choices"][0]
        text = (choice.get("message") or {}).get("content") or ""
        cost = 0.0 if cached else float((resp.get("usage") or {}).get("cost") or 0)
        with self._lock:
            self.calls += 1
            self.cached_calls += cached
            self.spent += cost
        data = parse_json(text) if schema else None
        return Reply(text, data, cost, cached, choice.get("finish_reason") or "")

    def _switch_key(self, failed_key: str) -> bool:
        """Move to the next fallback key once the current one is out of credit."""
        with self._lock:
            if self.api_key != failed_key:  # another thread already switched
                return True
            if not self.fallback_keys:
                return False
            self.api_key = self.fallback_keys.pop(0)
            print("OpenRouter key out of credit or over its limit; switching to the next key.")
            return True

    def _post(self, body: dict) -> dict:
        if not self.api_key:
            raise LLMError("OPENROUTER_API_KEY is not set, and this call is not cached.")
        attempt = 0
        while attempt <= self.max_retries:
            key = self.api_key
            try:
                resp = self._send(body)
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                if is_out_of_credit(e.code, detail):
                    if self._switch_key(key):
                        continue
                    raise SystemExit("OpenRouter: out of credit or over the key limit. "
                                     "Top up and rerun; finished calls are cached.")
                if e.code in RETRY_CODES and attempt < self.max_retries:
                    time.sleep(2 ** attempt)
                    attempt += 1
                    continue
                raise LLMError(f"HTTP {e.code}: {detail}") from e
            except OSError as e:  # URLError, timeouts, SSL errors, connection resets
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt)
                    attempt += 1
                    continue
                raise LLMError(f"network error: {e}") from e
            if resp.get("error") or not resp.get("choices"):  # some failures arrive with HTTP 200
                err = resp.get("error") or {}
                if is_out_of_credit(err.get("code"), str(err.get("message", ""))):
                    if self._switch_key(key):
                        continue
                    raise SystemExit("OpenRouter: out of credit or over the key limit. "
                                     "Top up and rerun; finished calls are cached.")
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt)
                    attempt += 1
                    continue
                raise LLMError(f"API error: {resp.get('error')}")
            return resp
        raise LLMError("retries exhausted")

    def _send(self, body: dict) -> dict:
        req = urllib.request.Request(
            f"{API}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                     "X-OpenRouter-Title": "cutoff-eval"},
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.load(r)


def is_out_of_credit(code, detail: str) -> bool:
    """402 = no credits; 403 with a limit/credit message = the key's own spending limit."""
    text = detail.lower()
    return code == 402 or (code == 403 and ("limit" in text or "credit" in text))


def parse_json(text: str) -> dict | None:
    """Parse a JSON reply, tolerating ```json fences around it."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.rsplit("```", 1)[0]
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        return None


# ----- model catalog (public, no key needed) -----

def strip_model(m: dict) -> dict:
    return {k: m[k] for k in CATALOG_FIELDS if k in m}


def model_catalog(cache_path: Path, max_age_hours: float = 24) -> dict[str, dict]:
    """Model id -> pricing, supported parameters, reasoning info. Cached for a day."""
    if not cache_path.exists() or time.time() - cache_path.stat().st_mtime > max_age_hours * 3600:
        with urllib.request.urlopen(f"{API}/models", timeout=60) as r:
            models = [strip_model(m) for m in json.load(r)["data"]]
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(models))
    return {m["id"]: m for m in json.loads(cache_path.read_text())}


def model_info(catalog: dict, model: str) -> dict:
    if model not in catalog:
        raise SystemExit(f"Unknown OpenRouter model id: {model!r}. See https://openrouter.ai/models")
    return catalog[model]


def call_params(info: dict, temperature: float | None = None, reasoning_effort: str | None = None,
                max_tokens: int | None = None) -> dict:
    """Only the parameters this model supports, so require_parameters never blocks routing."""
    supported = set(info.get("supported_parameters", []))
    params = {}
    if temperature is not None and "temperature" in supported:
        params["temperature"] = temperature
    if max_tokens is not None and "max_tokens" in supported:
        params["max_tokens"] = max_tokens
    if reasoning_effort and "reasoning" in supported:
        mandatory = (info.get("reasoning") or {}).get("mandatory")
        effort = "minimal" if reasoning_effort == "none" and mandatory else reasoning_effort
        params["reasoning"] = {"effort": effort, "exclude": True}
    return params


def require_structured_output(info: dict) -> None:
    if "structured_outputs" not in info.get("supported_parameters", []):
        raise SystemExit(f"{info['id']} does not support structured outputs; pick another model.")


def estimate_cost(info: dict, prompt_tokens: int, completion_tokens: int) -> float:
    p = info.get("pricing", {})
    return prompt_tokens * float(p.get("prompt", 0)) + completion_tokens * float(p.get("completion", 0))


def approx_tokens(text: str) -> int:
    return len(text) // 4 + 1


def confirm_cost(estimate: float, limit: float, assume_yes: bool = False) -> None:
    print(f"Estimated cost of uncached calls: ${estimate:.2f} (rough)")
    if estimate > limit and not assume_yes:
        try:
            answer = input(f"That is above ${limit:.2f}. Continue? [y/N] ").strip().lower()
        except EOFError:  # not interactive
            answer = ""
        if answer != "y":
            raise SystemExit("Aborted before spending. Rerun with --yes once you agree to the cost.")
