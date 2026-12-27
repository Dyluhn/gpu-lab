"""Map portable inference cases to JSON APIs. Never include request or response text in errors."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

from gpu_lab.engines.profile import (
    MAX_BYTES,
    MISSING,
    EngineError,
    Profile,
    strict_json,
)


@dataclass(frozen=True)
class Reply:
    output: object
    tokens: int | None
    first: float | None

    def __post_init__(self):
        if (
            self.output is None
            or self.output == []
            or self.output == {}
            or isinstance(self.output, str)
            and not self.output.strip()
        ):
            raise EngineError("empty inference output")
        if self.tokens is not None and (type(self.tokens) is not int or not 0 <= self.tokens < 2**63):
            raise EngineError("invalid output token count")


def substitute(template, variables):
    """Only replace complete JSON values. A prompt cannot introduce fields or additional substitutions."""
    if isinstance(template, dict):
        return {k: substitute(v, variables) for k, v in template.items()}
    if isinstance(template, list):
        return [substitute(v, variables) for v in template]
    return variables.get(template, template) if isinstance(template, str) else template


def lookup(value, path):
    if path is None:
        return value
    for key in path.split("."):
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and key.isascii() and key.isdigit() and int(key) < len(value):
            value = value[int(key)]
        else:
            return MISSING
    return value


def parse_json(data):
    try:
        return strict_json(data)
    except (ValueError, RecursionError, OverflowError):
        raise EngineError("engine returned invalid JSON") from None


def body_for(profile, value, budget):
    cfg, protocol = profile.settings, profile.protocol
    model, stream = cfg.get("model"), cfg.get("stream", False)
    options = cfg.get("options", {})
    if protocol == "http":
        return substitute(cfg["request"], {"$input": value, "$model": model, "$max_tokens": budget})
    if protocol == "ollama":
        return {
            "model": model,
            "prompt": value,
            "stream": stream,
            "options": {**options, "num_predict": budget},
        }
    body = {**options, "model": model, cfg.get("token_field", "max_tokens"): budget, "stream": stream}
    if protocol == "openai":
        body["messages"] = value if isinstance(value, list) else [{"role": "user", "content": value}]
    else:
        body["prompt"] = value
    if stream and cfg.get("include_usage", True):
        body["stream_options"] = {"include_usage": True}
    return body


def endpoint(profile):
    cfg, protocol = profile.settings, profile.protocol
    parts = urlsplit(cfg["url"])
    path = parts.path.rstrip("/")
    if protocol == "http":
        return (
            parts.path or "/",
            cfg.get("framing", "json"),
            cfg.get("output"),
            cfg.get("tokens"),
            cfg.get("done"),
        )
    if protocol == "ollama":
        if not path.endswith("/api/generate"):
            path += "/generate" if path.endswith("/api") else "/api/generate"
        return path, "ndjson" if cfg.get("stream") else "json", "response", "eval_count", "done"
    route = "/chat/completions" if protocol == "openai" else "/completions"
    if not path.endswith("/v1" + route):
        if not path.endswith("/v1"):
            path += "/v1"
        path += route
    if protocol == "openai":
        output = "choices.0.delta.content" if cfg.get("stream") else "choices.0.message.content"
    else:
        output = "choices.0.text"
    return path, "sse" if cfg.get("stream") else "json", output, "usage.completion_tokens", None


def frames(response, framing):
    """Yield NDJSON records or multi-line SSE events, with a cap across the entire response."""
    group = []
    remaining = MAX_BYTES
    while True:
        line = response.readline(remaining + 1)
        if not line:
            if group:
                yield b"\n".join(group)
            return
        remaining -= len(line)
        if remaining < 0:
            raise EngineError("response exceeds 16 MiB")
        line = line.rstrip(b"\r\n")
        if framing == "ndjson":
            if line.strip():
                yield line
        elif line.startswith(b"data:"):
            group.append(line[5:].removeprefix(b" "))
        elif not line and group:
            payload = b"\n".join(group)
            group.clear()
            if payload.strip():
                yield payload


def decode(response, framing, output_path, token_path, done_path):
    if framing == "json":
        payload = response.read(MAX_BYTES + 1)
        if len(payload) > MAX_BYTES:
            raise EngineError("response exceeds 16 MiB")
        if getattr(response, "length", None):
            raise EngineError("incomplete HTTP body")
        obj = parse_json(payload)
        if isinstance(obj, dict) and obj.get("error"):
            raise EngineError("engine reported an error")
        if done_path and lookup(obj, done_path) is not True:
            raise EngineError("engine reported incomplete generation")
        value = lookup(obj, output_path)
        if value is MISSING:
            raise EngineError("missing output field")
        tokens = lookup(obj, token_path) if token_path else None
        return Reply(value, None if tokens is MISSING else tokens, None)

    chunks = []
    first = tokens = None
    for raw in frames(response, framing):
        if framing == "sse" and raw.strip() == b"[DONE]" and not done_path:
            break
        obj = parse_json(raw)
        if isinstance(obj, dict) and obj.get("error"):
            raise EngineError("engine reported a stream error")
        part = lookup(obj, output_path)
        if part is not MISSING and part is not None and part != "":
            if not isinstance(part, str):
                raise EngineError("stream content must be text")
            first = first or time.monotonic()
            chunks.append(part)
        if token_path and (count := lookup(obj, token_path)) is not MISSING and count is not None:
            tokens = count
        if done_path and lookup(obj, done_path) is True:
            break
    else:
        raise EngineError("stream closed without a completion marker")
    return Reply("".join(chunks), tokens, first)


class HTTP:
    def __init__(self, profile: Profile):
        self.profile = profile
        self.parts = urlsplit(profile.settings["url"])
        self.path, *self.layout = endpoint(profile)
        self.headers = {"Content-Type": "application/json", **profile.headers()}
        self.active = set()
        self.lock = threading.Lock()
        self.closed = False

    @staticmethod
    def stop(sock):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def close(self):
        with self.lock:
            self.closed = True
            for sock in self.active:
                self.stop(sock)

    def request(self, index, value, budget, timeout):
        deadline = time.monotonic() + timeout
        cls = http.client.HTTPSConnection if self.parts.scheme == "https" else http.client.HTTPConnection
        conn = cls(self.parts.hostname, self.parts.port, timeout=timeout)
        body = bytearray()
        encoder = json.JSONEncoder(allow_nan=False, ensure_ascii=False)
        for piece in encoder.iterencode(body_for(self.profile, value, budget)):
            body.extend(piece.encode())
            if len(body) > MAX_BYTES:
                raise EngineError("request exceeds 16 MiB")
        timer = sock = None
        try:
            conn.connect()
            sock = conn.sock
            with self.lock:
                if self.closed:
                    raise EngineError("request cancelled")
                self.active.add(sock)
            # A socket timeout alone still allows a trickling stream to run forever.
            timer = threading.Timer(max(0, deadline - time.monotonic()), self.stop, args=(sock,))
            timer.daemon = True
            timer.start()
            conn.request("POST", self.path, body=body, headers=self.headers)
            with conn.getresponse() as response:
                if not 200 <= response.status < 300:
                    raise EngineError(f"HTTP {response.status}")
                reply = decode(response, *self.layout)
            if time.monotonic() >= deadline:
                raise EngineError("request timed out")
            return reply
        except TimeoutError:
            raise EngineError("request timed out") from None
        except (OSError, http.client.HTTPException, ValueError, EngineError) as exc:
            if time.monotonic() >= deadline:
                raise EngineError("request timed out") from None
            if isinstance(exc, EngineError):
                raise
            raise EngineError(f"HTTP request failed ({type(exc).__name__})") from None
        finally:
            if timer:
                timer.cancel()
            with self.lock:
                self.active.discard(sock)
            conn.close()
