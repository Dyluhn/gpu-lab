"""Request features (contract/README.md, `features`): one known-answer request each. A feature whose answer cannot
be judged (no usage, no multibyte output) is skipped with the reason, never passed."""
from __future__ import annotations

import json

from gpu_lab.contract.engine.client import RequestError, token_logprobs
from gpu_lab.contract.engine.env import CHAT, Env
from gpu_lab.contract.engine.verdict import Cell

TOKENS = 24
# Room for a reasoning model to finish thinking before the structured answer: at 64 tokens a 27B reasoning model on
# radiance 2.1.0 was cut mid-thought (json_schema came back empty, the tool call half-written in content, 2026-11-18).
STRUCTURED_TOKENS = 1024


def _structured_tokens(env: Env) -> int:
    limit = env.facts.max_model_len
    return STRUCTURED_TOKENS if limit is None else min(STRUCTURED_TOKENS, limit // 2)
MAX_TOKENS = 7
TOP_K = 3
SEED, TEMPERATURE = 1234, 0.8
# A raw continuation already inside Japanese text: an instruction ("translate into Japanese") makes a reasoning model
# think in English first, and 24 tokens never reach the Japanese (2026-11-18, a 27B reasoning model: skipped).
UTF8_PROMPT = "A Japanese folk tale, continued in Japanese:\n\n昔々、ある山奥の小さな村に、"
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}, "population": {"type": "integer"},
                                           "coastal": {"type": "boolean"}},
          "required": ["city", "population", "coastal"], "additionalProperties": False}
TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "The current weather in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                   "required": ["city", "unit"]}}}
RULES = {"completions": "answers", "chat": "answers", "max_tokens": "exact_count", "stop": "truncates",
         "n": "choices", "logprobs": "per_token", "chat_logprobs": "per_token", "seed": "repeatable",
         "stream": "equals_non_stream", "stream_usage": "usage_chunk", "utf8": "valid_utf8",
         "json_schema": "matches_schema", "tools": "tool_call"}


class Verdict(Exception):
    """Raised inside a feature to end it with a status and a reason."""

    def __init__(self, status: str, reason: str, evidence: dict | None = None):
        super().__init__(reason)
        self.status, self.reason, self.evidence = status, reason, evidence or {}


def _need(ok: bool, reason: str, evidence: dict | None = None) -> None:
    if not ok:
        raise Verdict("fail", reason, evidence)


def _text(resp: dict, index: int = 0) -> str:
    choice = (resp.get("choices") or [{}] * (index + 1))[index]
    return choice.get("text") if "text" in choice else ((choice.get("message") or {}).get("content") or "")


def _prompt(env: Env) -> str:
    return env.prompts.distinct(0, 1, 32)


def _user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def completions(env: Env) -> dict:
    text = _text(env.complete(_prompt(env), 8))
    _need(bool(text), "200 with an empty completion")
    return {"text": text}


def chat(env: Env) -> dict:
    resp = env.client.post_json(CHAT, env.chat_body(_user("Say hello in one sentence."), 8))
    message = (resp.get("choices") or [{}])[0].get("message") or {}
    # A reasoning model answers inside its thinking first, which engines return as reasoning_content (or reasoning)
    # with content empty until the thinking ends: generated text in either field shows the endpoint works.
    text, thinking = _text(resp), message.get("reasoning_content") or message.get("reasoning") or ""
    _need(bool(text or thinking), "200 with empty chat content and no reasoning_content", {"message": message})
    return {"text": text, "reasoning": thinking}


def max_tokens(env: Env) -> dict:
    resp = env.complete(_prompt(env), MAX_TOKENS)
    finish = (resp.get("choices") or [{}])[0].get("finish_reason")
    n = (resp.get("usage") or {}).get("completion_tokens")
    if n is None:
        raise Verdict("skip", "the answer has no usage.completion_tokens to count")
    _need(n <= MAX_TOKENS, f"max_tokens {MAX_TOKENS} but {n} tokens came back", {"finish_reason": finish})
    if finish != "length":
        raise Verdict("skip", f"finish_reason {finish!r} after {n} tokens: the model ended before max_tokens")
    _need(n == MAX_TOKENS, f"finish_reason length after {n} tokens, not {MAX_TOKENS}")
    return {"completion_tokens": n}


def _stop_string(text: str) -> tuple[str, int] | None:
    """A short substring from the middle whose first occurrence is where it was taken."""
    for start in range(len(text) // 2, len(text) - 5):
        s = text[start:start + 5]
        if s == s.strip() and text.find(s) == start:
            return s, start
    return None


def stop(env: Env) -> dict:
    full = _text(env.complete(_prompt(env), TOKENS))
    found = _stop_string(full)
    if found is None:
        raise Verdict("skip", f"no stop string occurs once in the middle of the greedy output {full!r}")
    s, at = found
    resp = env.complete(_prompt(env), TOKENS, stop=[s])
    text, finish = _text(resp), resp["choices"][0].get("finish_reason")
    evidence = {"stop": s, "expected": full[:at], "got": text, "finish_reason": finish}
    _need(text == full[:at] and finish == "stop", f"stop {s!r} should end the text before it with finish_reason "
                                                 f"stop; got {text[-40:]!r} with {finish!r}", evidence)
    return evidence


def n(env: Env) -> dict:
    resp = env.complete(_prompt(env), 8, n=2, temperature=TEMPERATURE, seed=SEED)
    indexes = sorted(c.get("index") for c in resp.get("choices") or [])
    _need(indexes == [0, 1], f"n=2 returned choices {indexes}")
    return {"choices": 2}


def _check_logprobs(entries: list, count: int | None, what: str) -> dict:
    _need(bool(entries), f"{what}: no logprobs in the answer")
    if count is not None:
        _need(len(entries) == count, f"{what}: {len(entries)} logprob entries for {count} tokens")
    # completions-style top_logprobs is a dict keyed by token text, so two tokens that decode alike collapse:
    # an entry may carry fewer than k, but the widest must carry k (k + 1: the sampled token added) and none more
    sizes = sorted({len(top) for _, _, top in entries})
    _need(sizes[0] >= 1 and sizes[-1] in (TOP_K, TOP_K + 1),
          f"{what}: top-{TOP_K} asked, entries carry {sizes} candidates")
    return {"entries": len(entries), "candidates": sizes}


def logprobs(env: Env) -> dict:
    resp = env.complete(_prompt(env), 8, logprobs=TOP_K)
    entries = token_logprobs((resp.get("choices") or [{}])[0].get("logprobs"))
    return _check_logprobs(entries, (resp.get("usage") or {}).get("completion_tokens"), "completions")


def chat_logprobs(env: Env) -> dict:
    resp = env.client.post_json(CHAT, env.chat_body(_user("Name three colours."), 8, logprobs=True,
                                                    top_logprobs=TOP_K))
    entries = token_logprobs((resp.get("choices") or [{}])[0].get("logprobs"))
    return _check_logprobs(entries, (resp.get("usage") or {}).get("completion_tokens"), "chat")


def seed(env: Env) -> dict:
    texts = [_text(env.complete(_prompt(env), TOKENS, temperature=TEMPERATURE, seed=SEED)) for _ in range(2)]
    _need(texts[0] == texts[1] and bool(texts[0]), f"seed {SEED} at temperature {TEMPERATURE} twice differs",
          {"texts": texts})
    return {"text": texts[0]}


def stream(env: Env) -> dict:
    whole = _text(env.complete(_prompt(env), TOKENS))
    parts = env.stream(_prompt(env), TOKENS).text
    _need(parts == whole and bool(whole), "streamed deltas do not add up to the non-streamed text",
          {"streamed": parts, "whole": whole})
    return {"text": whole}


def stream_usage(env: Env) -> dict:
    s = env.stream(_prompt(env), 8)
    _need(isinstance((s.usage or {}).get("completion_tokens"), int),
          "stream_options.include_usage asked, no usage chunk came", {"usage": s.usage})
    return {"usage": s.usage}


def utf8(env: Env) -> dict:
    whole = _text(env.complete(UTF8_PROMPT, TOKENS))
    parts = env.stream(UTF8_PROMPT, TOKENS).text
    evidence = {"streamed": parts, "whole": whole}
    _need("�" not in parts and "�" not in whole, "U+FFFD in the output: a character was split", evidence)
    _need(parts == whole, "streamed text differs from the non-streamed text", evidence)
    if all(ord(ch) < 128 for ch in whole):
        raise Verdict("skip", "the output had no multibyte characters, so nothing was checked", evidence)
    return evidence


def _matches(value, schema: dict) -> bool:
    kind = schema.get("type")
    if "enum" in schema and value not in schema["enum"]:
        return False
    if kind == "object":
        props = schema.get("properties", {})
        return (isinstance(value, dict) and all(k in value for k in schema.get("required", []))
                and (schema.get("additionalProperties", True) or set(value) <= set(props))
                and all(_matches(value[k], props[k]) for k in value if k in props))
    checks = {"string": lambda v: isinstance(v, str), "boolean": lambda v: isinstance(v, bool),
              "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
              "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)}
    return checks.get(kind, lambda v: True)(value)


def _parse(text: str, what: str, evidence: dict | None = None):
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        raise Verdict("fail", f"{what} is not JSON: {str(text)[:80]!r}", evidence) from None


def json_schema(env: Env) -> dict:
    fmt = {"type": "json_schema", "json_schema": {"name": "city", "schema": SCHEMA, "strict": True}}
    resp = env.client.post_json(CHAT, env.chat_body(_user("Describe a city as JSON."), _structured_tokens(env),
                                                    response_format=fmt))
    choice = (resp.get("choices") or [{}])[0]
    evidence = {"finish_reason": choice.get("finish_reason"), "message": choice.get("message")}
    value = _parse(_text(resp), "the response_format json_schema output", evidence)
    _need(_matches(value, SCHEMA), f"the output does not match the schema: {value!r}")
    return {"value": value}


def tools(env: Env) -> dict:
    body = env.chat_body(_user("What is the weather in Lisbon?"), _structured_tokens(env), tools=[TOOL],
                         tool_choice={"type": "function", "function": {"name": "get_weather"}})
    choice = (env.client.post_json(CHAT, body).get("choices") or [{}])[0]
    message = choice.get("message") or {}
    calls = message.get("tool_calls") or []
    _need(bool(calls), f"a forced tool call returned no tool_calls (content {message.get('content')!r})",
          {"finish_reason": choice.get("finish_reason"), "message": message})
    function = calls[0].get("function") or {}
    _need(function.get("name") == "get_weather", f"tool call names {function.get('name')!r}")
    arguments = _parse(function.get("arguments"), "the tool call's arguments")
    _need(_matches(arguments, TOOL["function"]["parameters"]), f"arguments do not match: {arguments!r}")
    return {"arguments": arguments}


FEATURES = {"completions": completions, "chat": chat, "max_tokens": max_tokens, "stop": stop, "n": n,
            "logprobs": logprobs, "chat_logprobs": chat_logprobs, "seed": seed, "stream": stream,
            "stream_usage": stream_usage, "utf8": utf8, "json_schema": json_schema, "tools": tools}


def features(env: Env, names: tuple) -> list[Cell]:
    cells = []
    for name in names:
        try:
            cell = Cell("features", name, RULES[name], "pass", evidence=FEATURES[name](env))
        except Verdict as v:
            cell = Cell("features", name, RULES[name], v.status, reason=v.reason, evidence=v.evidence)
        except RequestError as e:
            cell = Cell("features", name, RULES[name], "fail", reason=str(e))
        except (KeyError, IndexError, TypeError, AttributeError) as e:
            cell = Cell("features", name, RULES[name], "fail", reason=f"the answer has an unexpected shape: {e!r}")
        cells.append(cell)
    return cells
