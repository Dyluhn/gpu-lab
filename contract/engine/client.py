"""Minimal HTTP for an OpenAI-compatible server: JSON POST, SSE streams that record when each chunk arrived, and
GET text. Every call has a timeout; anything but a 200 with the expected body is a RequestError that names the
request, the status and the start of the body."""
from __future__ import annotations

import http.client
import json
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

EXCERPT = 300


class RequestError(Exception):
    """A request without a usable answer: refused, timed out, non-200, or not the JSON it should be."""

    def __init__(self, what: str, request: str, status: int | None = None, body: str = ""):
        self.status, self.body, self.request = status, body, request
        detail = (f" (HTTP {status})" if status else "") + (f": {body}" if body else "")
        super().__init__(f"{what}{detail}; request: {request}")


def excerpt(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= EXCERPT else f"{text[:EXCERPT]}... ({len(text)} chars)"


@dataclass
class Chunk:
    t: float       # time.monotonic() when it arrived
    text: str
    tokens: int    # from its logprobs when present, else 1


@dataclass
class Stream:
    t_send: float
    chunks: list[Chunk] = field(default_factory=list)
    t_first: float | None = None       # first event that carried output or a finish reason
    finish_reason: str | None = None
    usage: dict | None = None
    logprobs: list = field(default_factory=list)   # per-token entries, see token_logprobs()
    closed_early: bool = False

    @property
    def text(self) -> str:
        return "".join(c.text for c in self.chunks)

    @property
    def ttft(self) -> float | None:
        return None if self.t_first is None else self.t_first - self.t_send

    def chunk_tokens(self) -> int:
        return sum(c.tokens for c in self.chunks)


def token_logprobs(logprobs) -> list[tuple[str, float | None, list[tuple[str, float]]]]:
    """Either logprobs style -> [(token, logprob, [(candidate, logprob), ...] best first)]."""
    if not logprobs:
        return []
    if "content" in logprobs:   # chat style
        return [(e.get("token"), e.get("logprob"),
                 sorted(((t.get("token"), t.get("logprob")) for t in e.get("top_logprobs") or []),
                        key=lambda x: -x[1]))
                for e in logprobs.get("content") or []]
    tokens, values, tops = (logprobs.get("tokens") or [], logprobs.get("token_logprobs") or [],
                            logprobs.get("top_logprobs") or [])
    return [(token, values[i] if i < len(values) else None,
             sorted(((tops[i] or {}).items() if i < len(tops) else []), key=lambda x: -x[1]))
            for i, token in enumerate(tokens)]


class Client:
    def __init__(self, url: str, timeout: float = 900.0):
        parts = urlsplit(url.rstrip("/"))
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"--url {url!r}: expected http://host:port")
        self.url, self.timeout = url, timeout
        self.https, self.host, self.port = parts.scheme == "https", parts.hostname, parts.port
        prefix = parts.path.rstrip("/")
        self.prefix = prefix[:-3] if prefix.endswith("/v1") else prefix   # the API paths below carry /v1

    def _open(self, method: str, path: str, body, timeout: float):
        kind = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
        conn = kind(self.host, self.port, timeout=timeout)
        request = f"{method} {self.url}{path}" + (f" {excerpt(body)}" if body is not None else "")
        data = None if body is None else json.dumps(body).encode()
        headers = {} if body is None else {"Content-Type": "application/json"}
        try:
            conn.request(method, self.prefix + path, body=data, headers=headers)
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException) as e:
            conn.close()
            raise RequestError(f"no answer ({type(e).__name__}: {e})", request) from None
        if resp.status != 200:
            text = resp.read(4 * EXCERPT).decode("utf-8", "replace")
            conn.close()
            raise RequestError("non-200 answer", request, resp.status, excerpt(text))
        return conn, resp, request

    def _read(self, method: str, path: str, body, timeout: float | None) -> tuple[bytes, str]:
        conn, resp, request = self._open(method, path, body, timeout or self.timeout)
        try:
            return resp.read(), request
        except (OSError, http.client.HTTPException) as e:
            raise RequestError(f"answer cut off ({type(e).__name__}: {e})", request) from None
        finally:
            conn.close()

    def get_text(self, path: str, timeout: float | None = None) -> str:
        return self._read("GET", path, None, timeout)[0].decode("utf-8", "replace")

    def get_json(self, path: str, timeout: float | None = None) -> dict:
        return _json(*self._read("GET", path, None, timeout))

    def post_json(self, path: str, body: dict, timeout: float | None = None) -> dict:
        return _json(*self._read("POST", path, body, timeout))

    def stream(self, path: str, body: dict, timeout: float | None = None, on_chunk=None,
               close_after: int | None = None, until: threading.Event | None = None) -> Stream:
        """SSE stream. close_after: drop the connection after that many content chunks; until: drop it once the
        event is set (checked at each chunk). Either way closed_early is set."""
        timeout = timeout or self.timeout
        out = Stream(t_send=time.monotonic())
        conn, resp, request = self._open("POST", path, body, timeout)
        deadline = out.t_send + timeout
        try:
            while True:
                line = resp.readline()
                now = time.monotonic()
                if now > deadline:
                    raise RequestError(f"stream not finished after {timeout:g} s", request)
                if not line:
                    break
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                if _take(out, _event(data, request), now) and on_chunk:
                    on_chunk(out)
                if (close_after and len(out.chunks) >= close_after) or (until is not None and until.is_set()):
                    out.closed_early = True
                    break
        except (OSError, http.client.HTTPException) as e:
            raise RequestError(f"stream cut off ({type(e).__name__}: {e})", request) from None
        finally:
            resp.close()
            conn.close()
        return out


def _json(data: bytes, request: str) -> dict:
    try:
        value = json.loads(data.decode("utf-8", "replace"))
    except ValueError:
        raise RequestError("answer is not JSON", request, 200, excerpt(data.decode("utf-8", "replace"))) from None
    if not isinstance(value, dict):
        raise RequestError("answer is not a JSON object", request, 200, excerpt(value))
    return value


def _event(data: bytes, request: str) -> dict:
    """Bytes are decoded leniently on purpose: a multibyte character split across events shows up as U+FFFD."""
    text = data.decode("utf-8", "replace")
    try:
        event = json.loads(text)
    except ValueError:
        raise RequestError("stream event is not JSON", request, 200, excerpt(text)) from None
    if not isinstance(event, dict):
        raise RequestError("stream event is not a JSON object", request, 200, excerpt(text))
    if "error" in event:
        raise RequestError("error event in the stream", request, 200, excerpt(event["error"]))
    return event


def _take(out: Stream, event: dict, now: float) -> bool:
    """Fold one event into the stream; True when it added a content chunk."""
    if event.get("usage"):
        out.usage = event["usage"]
    added = False
    for choice in event.get("choices") or []:
        if choice.get("index", 0) != 0:
            continue
        text = choice.get("text")
        if text is None:
            text = (choice.get("delta") or {}).get("content") or ""
        entries = token_logprobs(choice.get("logprobs"))
        out.logprobs.extend(entries)
        if choice.get("finish_reason"):
            out.finish_reason = choice["finish_reason"]
        if text or entries:
            out.chunks.append(Chunk(now, text, len(entries) or 1))
            added = True
        if out.t_first is None and (text or entries or choice.get("finish_reason")):
            out.t_first = now
    return added
