"""Validate profiles and case files before creating a client or starting an engine."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

PRESETS = ("openai", "completions", "ollama")
LOCAL = ("stdio", "command", "python")
PROTOCOLS = (*PRESETS, "http", *LOCAL)
MAX_BYTES = 16 * 1024 * 1024
MAX_REQUESTS = 100_000
HTTP_KEYS = {"url", "api_key_env", "headers_env"}
PATH = re.compile(r"[\w-]+(?:[.][\w-]+)*")
ENV = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]*")
MISSING = object()


class EngineError(Exception):
    """An operational error suitable for a public report. Never include a response or a prompt."""


def unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("duplicate JSON key")
        result[name] = value
    return result


def strict_json(data: bytes):
    obj = json.loads(data.decode("utf-8"), object_pairs_hook=unique)
    # Also reject non-finite doubles from overflow, and orphaned surrogate escapes.
    json.dumps(obj, allow_nan=False, ensure_ascii=False).encode()
    return obj


def text(s):
    return isinstance(s, str) and bool(s.strip()) and s.isprintable()


def inputs(value):
    if isinstance(value, list):
        for v in value:
            yield from inputs(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from inputs(v)
    elif isinstance(value, str):
        yield value


def read_file(path: Path):
    with path.open("rb") as f:
        data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("engine profiles and case files must each fit in 16 MiB")
    return data


@dataclass(frozen=True)
class Profile:
    protocol: str
    settings: dict
    root: Path
    digest: str

    def headers(self):
        headers = {}
        for header, name in self.settings.get("headers_env", {}).items():
            headers[header] = header_value(name)
        if name := self.settings.get("api_key_env"):
            headers["Authorization"] = "Bearer " + header_value(name)
        return headers


def header_value(name):
    value = os.environ.get(name)
    if not value or not value.isascii() or not value.isprintable() or not value.strip():
        raise ValueError(f"missing or invalid HTTP header environment variable {name}")
    return value


def validate_profile(cfg: dict, root: Path, digest: str) -> Profile:
    protocol = cfg.get("protocol")
    if type(cfg.get("schema")) is not int or cfg["schema"] != 1 or protocol not in PROTOCOLS:
        raise ValueError("expected engine schema = 1 and protocol from " + ", ".join(PROTOCOLS))
    allowed = {"schema", "protocol", "model"}
    if protocol == "python":
        allowed |= {"interpreter", "function", "script"}
    elif protocol in LOCAL:
        allowed.add("command")
    else:
        allowed |= HTTP_KEYS
        if protocol == "http":
            allowed |= {"request", "output", "tokens", "framing", "done"}
        else:
            allowed |= {"stream", "options"}
            if protocol != "ollama":
                allowed.add("include_usage")
            if protocol == "openai":
                allowed.add("token_field")
    if cfg.keys() - allowed:
        raise ValueError(f"unknown setting for {protocol} profile: {min(cfg.keys() - allowed)}")
    if ("model" in cfg or protocol in PRESETS) and not text(cfg.get("model")):
        raise ValueError("expected a model name")
    if protocol == "python":
        function = cfg.get("function", "predict")
        if not text(function) or not function.isidentifier() or not text(cfg.get("interpreter", "$python")):
            raise ValueError("expected a Python function name and interpreter")
        if not text(cfg.get("script")) or not (root / cfg["script"]).is_file():
            raise ValueError("expected a Python script relative to the engine profile")
        return Profile(protocol, cfg, root, digest)
    if protocol in LOCAL:
        cmd = cfg.get("command")
        if not isinstance(cmd, list) or not cmd or not all(text(s) for s in cmd):
            raise ValueError("command must be a nonempty array of literal arguments")
        return Profile(protocol, cfg, root, digest)

    url = cfg.get("url")
    try:
        parts = urlsplit(url) if text(url) else None
        if (
            not parts
            or parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.port == 0
            or parts.username is not None
            or parts.fragment
            or parts.query
            or not url.isascii()
            or any(c.isspace() for c in url)
            or "\\" in url
        ):
            raise ValueError
    except ValueError:
        raise ValueError("expected HTTP(S) URL without credentials, query or fragment") from None
    headers = cfg.get("headers_env", {})
    if not isinstance(headers, dict):
        raise TypeError("headers_env must map header names to environment variables")
    reserved = {
        "connection",
        "transfer-encoding",
        "content-length",
        "host",
        "content-type",
        "accept-encoding",
    }
    if "api_key_env" in cfg:
        reserved.add("authorization")
        if not isinstance(cfg["api_key_env"], str) or not ENV.fullmatch(cfg["api_key_env"]):
            raise ValueError("api_key_env must name an environment variable")
    for key, value in headers.items():
        if (
            not re.fullmatch("[A-Za-z0-9-]+", key)
            or key.lower() in reserved
            or not isinstance(value, str)
            or not ENV.fullmatch(value)
        ):
            raise ValueError("invalid, duplicate or reserved headers_env entry")
        reserved.add(key.lower())

    if protocol == "http":
        if "$input" not in inputs(cfg.get("request")):
            raise ValueError('HTTP request must be a JSON template containing "$input"')
        if "$model" in inputs(cfg["request"]) and "model" not in cfg:
            raise ValueError("$model requires a model")
        for field in ("output", "tokens", "done"):
            if field in cfg and (not text(cfg[field]) or not PATH.fullmatch(cfg[field])):
                raise ValueError(f"{field} must be a dotted field path")
        framing = cfg.get("framing", "json")
        if framing not in ("json", "sse", "ndjson"):
            raise ValueError("framing must be json, sse or ndjson")
        if framing == "json" and "done" in cfg:
            raise ValueError("done is a stream field")
        if framing != "json" and "output" not in cfg:
            raise ValueError("streaming HTTP requires an output field")
        if framing == "ndjson" and "done" not in cfg:
            raise ValueError("ndjson requires a boolean done field path")
    else:
        for name in ("stream", "include_usage"):
            if name in cfg and type(cfg[name]) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if "include_usage" in cfg and not cfg.get("stream"):
            raise ValueError("include_usage requires stream = true")
        if cfg.get("token_field", "max_tokens") not in ("max_tokens", "max_completion_tokens"):
            raise ValueError("token_field must be max_tokens or max_completion_tokens")
        options = cfg.get("options", {})
        if not isinstance(options, dict) or options.keys() & {
            "messages",
            "model",
            "stream",
            "prompt",
            "stream_options",
            "max_tokens",
            "max_completion_tokens",
            "num_predict",
            "n",
        }:
            raise ValueError("options must be a table of additional generation parameters")
    try:
        json.dumps(cfg, allow_nan=False)
    except (TypeError, ValueError):
        raise ValueError("engine settings must contain only finite JSON data") from None
    return Profile(protocol, cfg, root, digest)


def load_profile(path: Path) -> Profile:
    raw = read_file(path)
    try:
        cfg = tomllib.loads(raw.decode())
    except (ValueError, RecursionError):
        raise ValueError("invalid engine profile TOML") from None
    return validate_profile(cfg, path.resolve().parent, hashlib.sha256(raw).hexdigest())


def load_cases(data: bytes, protocol: str) -> list[dict]:
    cases = []
    for index, line in enumerate(data.splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = strict_json(line)
        except (ValueError, RecursionError):
            raise ValueError(f"invalid JSON on case line {index}") from None
        if (
            not isinstance(case, dict)
            or case.keys() - {"input", "expected", "contains", "atol"}
            or case.get("input") is None
        ):
            raise ValueError(f"case line {index} needs input and optional expected, contains or atol")
        value = case["input"]
        if isinstance(value, str) and not value.strip():
            raise ValueError(f"empty input on case line {index}")
        if (
            protocol == "openai"
            and not isinstance(value, str)
            and (
                not isinstance(value, list)
                or not value
                or not all(
                    isinstance(message, dict)
                    and text(message.get("role"))
                    and ("content" in message or "tool_calls" in message)
                    for message in value
                )
            )
        ):
            raise ValueError(f"openai requires text or a nonempty messages array on case line {index}")
        if protocol in ("completions", "ollama", "command") and not isinstance(value, str):
            raise ValueError(f"{protocol} requires text input on case line {index}")
        if "contains" in case and (
            "expected" in case or not isinstance(case["contains"], str) or not case["contains"]
        ):
            raise ValueError(f"case line {index} needs a nonempty contains string or expected")
        if "atol" in case and (
            "expected" not in case
            or type(case["atol"]) not in (int, float)
            or not math.isfinite(case["atol"])
            or case["atol"] < 0
        ):
            raise ValueError(f"case line {index} needs expected and a finite nonnegative atol")
        cases.append(case)
    if not cases:
        raise ValueError("provide at least one input case")
    return cases


def validate_run(profile, cases, *, repeat=1, concurrency=1, warmup=0, max_tokens=64, timeout=60):
    if not (1 <= repeat and 0 <= warmup and 1 <= max_tokens and 0 < timeout and math.isfinite(timeout)):
        raise ValueError("expected positive repeat, max_tokens, finite timeout and nonnegative warmup")
    total = len(cases) * repeat
    if total + warmup > MAX_REQUESTS:
        raise ValueError(f"at most {MAX_REQUESTS} requests per step")
    if not 1 <= concurrency <= min(total, 128):
        raise ValueError("concurrency must be between 1 and the number of measured requests, at most 128")
    if profile.protocol in ("stdio", "python") and concurrency != 1:
        raise ValueError(f"{profile.protocol} keeps a single adapter alive and requires concurrency = 1")
