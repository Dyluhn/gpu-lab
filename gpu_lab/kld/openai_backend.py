# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 gpu-lab contributors
"""Prompt-logprob KLD between two OpenAI-compatible servers, standard library only.

Each prompt goes to both servers' /v1/completions with echo=true, max_tokens=0 (or 1) and logprobs=K; the reply's
choices[0].logprobs carries, per prompt token, the token string, its text offset and the top-K logprobs the model
gave for that position (the vLLM / legacy OpenAI shape). Positions are aligned by token string and text offset and
scored with kld.scoring (method topk_approx). A server that does not return prompt logprobs is refused by name.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from .scoring import KLDError, Records, score_topk, write_jsonl

DEFAULT_PROMPTS = (
    "The quick brown fox jumps over the lazy dog while the farmer watches from the porch.",
    "In 1905 Albert Einstein published four papers that changed physics: on the photoelectric effect, "
    "Brownian motion, special relativity and mass-energy equivalence.",
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    "To make bread, mix flour, water, salt and yeast, knead the dough until smooth, and let it rise for an hour.",
    "The mitochondria is the organelle that produces most of the chemical energy a cell needs, stored as ATP.",
    "Les montagnes enneigées se reflètent dans le lac calme au lever du soleil.",
)

NO_PROMPT_LOGPROBS = ("does not return prompt logprobs for echo=true + logprobs on /v1/completions (vLLM does; "
                      "llama.cpp's server does not, see kld/README.md)")


def load_prompts(path: str | Path | None) -> list[str]:
    """JSONL (each line a string or an object with "prompt" or "text") if the file ends in .jsonl, else one prompt
    per non-empty line. No file: DEFAULT_PROMPTS."""
    if path is None:
        return list(DEFAULT_PROMPTS)
    path = Path(path)
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if path.suffix != ".jsonl":
        prompts = lines
    else:
        prompts = []
        for n, line in enumerate(lines, 1):
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise KLDError(f"{path}:{n}: not JSON ({exc.msg})") from None
            if isinstance(item, dict):
                item = item.get("prompt", item.get("text"))
            if not isinstance(item, str) or not item:
                raise KLDError(f"{path}:{n}: expected a string or an object with a \"prompt\" or \"text\" string")
            prompts.append(item)
    if not prompts:
        raise KLDError(f"{path}: no prompts")
    return prompts


def api_key_from_env(name: str | None) -> str | None:
    """The bearer token comes from an environment variable only, never the command line."""
    if not name:
        return None
    value = os.environ.get(name)
    if not value:
        raise KLDError(f"--api-key-env {name}: that environment variable is not set or empty")
    return value


class Server:
    def __init__(self, role: str, url: str, model: str | None = None, api_key: str | None = None,
                 timeout: float = 120.0):
        self.role, self.model, self.api_key, self.timeout = role, model, api_key, timeout
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise KLDError(f"--{role}-url {url!r}: expected http(s)://host[:port]")
        base = url.rstrip("/")
        self.base = base[:-3] if base.endswith("/v1") else base
        self.url = url
        # a server on this machine is never reached through an HTTP proxy from the environment
        loopback = parsed.hostname in ("localhost", "::1") or parsed.hostname.startswith("127.")
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if loopback \
            else urllib.request.build_opener()

    @property
    def name(self) -> str:
        return f"{self.role} server ({self.url})"

    def _request(self, path: str, body: dict | None = None) -> Any:
        headers = {"Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base + path, data=data, headers=headers,
                                     method="POST" if body is not None else "GET")
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:500].decode("utf-8", "replace")
            raise KLDError(f"{self.name}: {path} returned HTTP {exc.code}: {detail}") from None
        except (urllib.error.URLError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise KLDError(f"{self.name}: cannot reach {path}: {reason}") from None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            raise KLDError(f"{self.name}: {path} did not return JSON") from None

    def resolve_model(self) -> str:
        if self.model:
            return self.model
        listing = self._request("/v1/models")
        ids = [m.get("id") for m in listing.get("data", []) if isinstance(m, dict)] if isinstance(listing, dict) else []
        if len(ids) != 1 or not isinstance(ids[0], str):
            raise KLDError(f"{self.name}: /v1/models lists {len(ids)} models; name one with "
                           f"--{self.role}-model")
        self.model = ids[0]
        return self.model

    def prompt_logprobs(self, prompt: str, top_k: int, max_tokens: int) -> list[tuple[str, int | None, dict | None]]:
        """[(token, text_offset, top logprobs or None)] for the prompt's tokens only."""
        reply = self._request("/v1/completions", {
            "model": self.resolve_model(), "prompt": prompt, "echo": True, "max_tokens": max_tokens,
            "logprobs": top_k, "temperature": 0.0})
        try:
            choice = reply["choices"][0]
        except (KeyError, IndexError, TypeError):
            raise KLDError(f"{self.name}: /v1/completions reply has no choices") from None
        lp = choice.get("logprobs") if isinstance(choice, dict) else None
        if not isinstance(lp, dict) or not isinstance(lp.get("tokens"), list) \
                or not isinstance(lp.get("top_logprobs"), list):
            raise KLDError(f"{self.name} {NO_PROMPT_LOGPROBS}: the reply has no choices[0].logprobs.tokens / "
                           "top_logprobs")
        tokens, tops = lp["tokens"], lp["top_logprobs"]
        offsets = lp.get("text_offset") if isinstance(lp.get("text_offset"), list) else None
        n_prompt = _prompt_token_count(reply, prompt, tokens, offsets)
        if n_prompt is None or n_prompt > len(tokens) or n_prompt > len(tops):
            raise KLDError(f"{self.name} {NO_PROMPT_LOGPROBS}: it returned logprobs for {len(tops)} token(s), "
                           f"the prompt has {n_prompt if n_prompt is not None else 'an unknown number of'}")
        prompt_tops = tops[:n_prompt]
        if n_prompt > 1 and all(t is None for t in prompt_tops[1:]):
            raise KLDError(f"{self.name} {NO_PROMPT_LOGPROBS}: every prompt position's top_logprobs is null")
        out = []
        for j in range(n_prompt):
            top = prompt_tops[j]
            if top is not None:
                if not isinstance(top, dict):
                    raise KLDError(f"{self.name}: top_logprobs[{j}] is not a token -> logprob map")
                top = {t: float(v) for t, v in top.items()
                       if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)} or None
            out.append((tokens[j], offsets[j] if offsets else None, top))
        return out


def _prompt_token_count(reply: dict, prompt: str, tokens: list, offsets: list | None) -> int | None:
    """usage.prompt_tokens when the server reports it; otherwise the tokens whose text offset is inside the prompt."""
    usage = reply.get("usage")
    if isinstance(usage, dict) and isinstance(usage.get("prompt_tokens"), int):
        return usage["prompt_tokens"]
    if offsets and len(offsets) == len(tokens):
        return sum(1 for o in offsets if isinstance(o, int) and o < len(prompt))
    return None


def _align(i: int, ref: list, cand: list, servers: tuple[Server, Server]) -> tuple[Records, Records]:
    """Records for one prompt per side, after checking both servers tokenised it identically."""
    ref_tokens, cand_tokens = [t for t, _, _ in ref], [t for t, _, _ in cand]
    if ref_tokens != cand_tokens or ([o for _, o, _ in ref] != [o for _, o, _ in cand]
                                     and all(o is not None for _, o, _ in ref + cand)):
        j = next((k for k, (a, b) in enumerate(zip(ref, cand)) if a[:2] != b[:2]), min(len(ref), len(cand)))
        at = lambda side: repr(side[j][0]) if j < len(side) else "end of prompt"  # noqa: E731
        raise KLDError(f"prompt {i}: the servers tokenise it differently ({len(ref)} reference tokens, {len(cand)} "
                       f"candidate tokens; first difference at position {j}: reference {at(ref)}, candidate "
                       f"{at(cand)}). KLD needs the same tokenizer on both {servers[0].url} and {servers[1].url}")
    ref_records, cand_records = {}, {}
    for j, ((token, _, ref_top), (_, _, cand_top)) in enumerate(zip(ref, cand)):
        if ref_top is None and cand_top is None:
            continue  # the first token has no distribution
        if ref_top is None or cand_top is None:
            missing = servers[0] if ref_top is None else servers[1]
            raise KLDError(f"prompt {i} position {j}: {missing.name} returned no logprobs there, the other did")
        ref_records[(i, j)], cand_records[(i, j)] = (token, ref_top), (token, cand_top)
    return ref_records, cand_records


def compare_servers(reference: Server, candidate: Server, prompts: list[str], top_k: int = 20,
                    max_tokens: int = 0, save_stem: str | Path | None = None) -> dict[str, Any]:
    if top_k < 1:
        raise KLDError(f"--top-k {top_k} must be at least 1")
    ref_records: Records = {}
    cand_records: Records = {}
    for i, prompt in enumerate(prompts):
        r, c = _align(i, reference.prompt_logprobs(prompt, top_k, max_tokens),
                      candidate.prompt_logprobs(prompt, top_k, max_tokens), (reference, candidate))
        ref_records.update(r)
        cand_records.update(c)
    saved = None
    if save_stem is not None:
        saved = saved_paths(save_stem)
        write_jsonl(saved["reference"], ref_records)
        write_jsonl(saved["candidate"], cand_records)
    servers = {s.role: {"url": s.url, "model": s.model} for s in (reference, candidate)}
    return score_topk(ref_records, cand_records, top_k=top_k, backend="openai", servers=servers,
                      **({"saved": saved} if saved else {}))


def saved_paths(stem: str | Path) -> dict[str, str]:
    """--save-logprobs STEM writes STEM.reference.jsonl and STEM.candidate.jsonl (a trailing .jsonl is dropped)."""
    stem = str(stem)
    stem = stem[:-len(".jsonl")] if stem.endswith(".jsonl") else stem
    return {"reference": f"{stem}.reference.jsonl", "candidate": f"{stem}.candidate.jsonl"}
