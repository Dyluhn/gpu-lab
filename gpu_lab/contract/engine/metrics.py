"""The server's /metrics (Prometheus text), read through a metrics map: canonical name -> series name and labels.

The defaults are vLLM's names. A map file (JSON) overrides or extends them:
  {"decode_steps": "engine:steps_decode_total",
   "kv_usage": {"series": "vllm:kv_cache_usage_perc", "labels": {"engine": "0"}},
   "graph_steps": {"json": "/stats", "sum": ["passes.played", "passes.audited"]},
   "prefix_hits": null}                       <- null: the server does not export it
A "json" entry reads a JSON page of the server instead of /metrics and sums the named fields (dotted paths); one
missing field makes the value None, as a missing series does. Keys starting with "_" are comments; any other
unknown key is refused by name.

graph_steps counts the decode steps (or passes) that replayed a recorded graph; graph_recorded, those issued live
because their graph was being recorded (or first seen); graph_passes, all of them in the same unit when that unit
is not decode_steps (an engine counting per-rank passes, drafts included). link_bytes counts the bytes one rank
sent over the card-to-card link (the tensor-parallel all-reduce)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULTS = {
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "kv_usage": "vllm:kv_cache_usage_perc",
    "prefix_hits": "vllm:prefix_cache_hits_total",
    "prefix_queries": "vllm:prefix_cache_queries_total",
    "generation_tokens": "vllm:generation_tokens_total",
    "preemptions": "vllm:num_preemptions_total",
}
OPTIONAL = ("decode_steps", "decode_step_seconds", "draft_tokens", "draft_accepted", "kv_capacity_tokens",
            "graph_steps", "graph_recorded", "graph_passes", "link_bytes")
CANONICAL = tuple(DEFAULTS) + OPTIONAL
FRACTIONS = frozenset({"kv_usage"})   # several matching series are not summed: the largest is reported

_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{(.*)\})?\s+(\S+)")
_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')


class MetricsError(ValueError):
    """A metrics map that cannot be used as written."""


@dataclass(frozen=True)
class Series:
    name: str
    labels: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class JsonSum:
    path: str                      # a GET route returning a JSON object, e.g. /stats
    fields: tuple[str, ...]        # dotted paths into it, summed


def parse_prometheus(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    out: dict[str, list] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE.match(line)
        if not match:
            continue
        try:
            value = float(match.group(3))
        except ValueError:
            continue
        out.setdefault(match.group(1), []).append((dict(_LABEL.findall(match.group(2) or "")), value))
    return out


def _series(key: str, value, path) -> Series | JsonSum | None:
    if value is None:
        return None
    if isinstance(value, str) and value:
        return Series(value)
    if isinstance(value, dict) and set(value) == {"json", "sum"}:
        route, fields = value["json"], value["sum"]
        if (isinstance(route, str) and route.startswith("/") and isinstance(fields, list) and fields
                and all(isinstance(f, str) and f for f in fields)):
            return JsonSum(route, tuple(fields))
    if isinstance(value, dict) and isinstance(value.get("series"), str) and set(value) <= {"series", "labels"}:
        labels = value.get("labels") or {}
        if isinstance(labels, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in labels.items()):
            return Series(value["series"], tuple(sorted(labels.items())))
    raise MetricsError(f"{path}: '{key}' must be a series name, null, {{\"series\": ..., \"labels\": {{...}}}} or "
                       f"{{\"json\": \"/route\", \"sum\": [\"dotted.field\", ...]}}")


def load_map(path: str | Path | None = None) -> dict[str, Series | JsonSum | None]:
    mapping: dict[str, Series | JsonSum | None] = {key: Series(name) for key, name in DEFAULTS.items()}
    mapping.update(dict.fromkeys(OPTIONAL))
    if path is None:
        return mapping
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise MetricsError(f"{path}: cannot read the metrics map ({e})") from None
    if not isinstance(raw, dict):
        raise MetricsError(f"{path}: a metrics map is a JSON object")
    for key, value in raw.items():
        if key.startswith("_"):
            continue
        if key not in CANONICAL:
            raise MetricsError(f"{path}: unknown metric '{key}' (known: {', '.join(CANONICAL)})")
        mapping[key] = _series(key, value, path)
    return mapping


class MetricsReader:
    def __init__(self, client, mapping: dict[str, Series | JsonSum | None]):
        self.client, self.mapping = client, mapping

    def has(self, name: str) -> bool:
        return self.mapping.get(name) is not None

    def read(self) -> dict[str, float | None]:
        """Canonical name -> value; None when the map names no series or the server exports none that match.
        Fetch each route once per read, so counters from the same page share one snapshot.
        When no entry maps to a Prometheus series, /metrics is not fetched at all."""
        has_prom = any(isinstance(s, Series) for s in self.mapping.values())
        parsed = parse_prometheus(self.client.get_text("/metrics", timeout=30)) if has_prom else {}
        paths = dict.fromkeys(s.path for s in self.mapping.values() if isinstance(s, JsonSum))
        pages = {path: self.client.get_json(path, timeout=30) for path in paths}
        return {name: _json_sum(pages[s.path], s) if isinstance(s, JsonSum) else _value(parsed, s, name in FRACTIONS)
                for name, s in self.mapping.items()}


def _json_sum(page, series: JsonSum) -> float | None:
    total = 0.0
    for field in series.fields:
        value = page
        for part in field.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        total += value
    return total


def _value(parsed, series: Series | None, fraction: bool) -> float | None:
    if series is None:
        return None
    wanted = dict(series.labels)
    values = [v for labels, v in parsed.get(series.name, []) if all(labels.get(k) == x for k, x in wanted.items())]
    if not values:
        return None
    return max(values) if fraction else sum(values)
