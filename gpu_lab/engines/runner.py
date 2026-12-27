"""Run reusable inference cases. Only measurements and anonymous case numbers enter the result."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from gpu_lab.engines.local import Local
from gpu_lab.engines.profile import (
    LOCAL,
    EngineError,
    Profile,
    load_cases,
    load_profile,
    read_file,
    validate_profile,
    validate_run,
)
from gpu_lab.engines.transport import HTTP

DEFAULTS = {"warmup": 0, "repeat": 1, "concurrency": 1, "max_tokens": 64, "timeout": 60}


@dataclass(frozen=True)
class Job:
    profile: Profile
    cases: list[dict]
    digest: str
    options: dict

    def plan(self):
        return {
            "schema": 1,
            "kind": "engine",
            "protocol": self.profile.protocol,
            "cases": len(self.cases),
            **({"profile_sha256": self.profile.digest} if self.profile.digest else {}),
            "cases_sha256": self.digest,
            **self.options,
        }


def prepare(profile_path, cases_path, *, direct=None, prompt=None, **options):
    if profile_path is not None:
        profile = load_profile(profile_path)
    else:
        from pathlib import Path

        encoded = json.dumps(direct, sort_keys=True).encode()
        profile = validate_profile(direct, Path.cwd(), hashlib.sha256(encoded).hexdigest())
    data = read_file(cases_path) if cases_path is not None else json.dumps({"input": prompt}).encode()
    cases = load_cases(data, profile.protocol)
    settings = {**DEFAULTS, **options}
    validate_run(profile, cases, **settings)
    return Job(profile, cases, hashlib.sha256(data).hexdigest(), settings)


def matches(value, expected, atol):
    if type(value) in (int, float) and type(expected) in (int, float):
        return abs(value - expected) <= atol
    if type(value) is not type(expected):
        return False
    if isinstance(value, list):
        return len(value) == len(expected) and all(matches(x, y, atol) for x, y in zip(value, expected))
    if isinstance(value, dict):
        return value.keys() == expected.keys() and all(matches(value[k], expected[k], atol) for k in value)
    return value == expected


def measure(client, case, index, case_index, options):
    start = time.monotonic()
    reply = client.request(index, case["input"], options["max_tokens"], options["timeout"])
    end = time.monotonic()
    elapsed = end - start
    row = {"id": index, "case": case_index + 1, "latency_ms": elapsed * 1000}
    if options["concurrency"] > 1:
        row["_interval"] = (start, end)
    if reply.first is not None:
        row["first_chunk_ms"] = (reply.first - start) * 1000
    if reply.tokens is not None:
        row["output_tokens"] = reply.tokens
    if "expected" in case:
        row["matched"] = matches(reply.output, case["expected"], case.get("atol", 0))
    elif "contains" in case:
        row["matched"] = isinstance(reply.output, str) and case["contains"] in reply.output
    return row


def summary(rows, elapsed):
    """Nearest-rank percentiles. Totals require complete usage records across requests."""

    def percentile(field, q):
        return sorted(r[field] for r in rows)[math.ceil(len(rows) * q) - 1]

    metrics = {
        "requests": len(rows),
        "assertions": sum("matched" in r for r in rows),
        "mismatches": sum(r.get("matched") is False for r in rows),
        "p50_ms": percentile("latency_ms", 0.50),
        "p95_ms": percentile("latency_ms", 0.95),
        "p99_ms": percentile("latency_ms", 0.99),
        "requests_per_s": len(rows) / elapsed,
    }
    if all("first_chunk_ms" in r for r in rows):
        metrics["first_chunk_p95_ms"] = percentile("first_chunk_ms", 0.95)
    if all("output_tokens" in r for r in rows):
        metrics["output_tokens"] = sum(r["output_tokens"] for r in rows)
        metrics["tokens_per_s"] = metrics["output_tokens"] / elapsed
    return metrics


def peak_overlap(samples):
    """Count simultaneous client requests. Warmups and response matching are outside the intervals."""
    events = []
    for row in samples:
        start, end = row.pop("_interval")
        if end > start:
            events.extend(((start, 1), (end, -1)))
    current = peak = 0
    for _, delta in sorted(events):
        current += delta
        peak = max(peak, current)
    return peak


def run(job, *, client=None):
    cfg = job.options
    count = len(job.cases)
    warmup = cfg["warmup"]
    total = cfg["repeat"] * count
    rows = []
    result = {**job.plan(), "samples": rows}
    if client is None:
        client = (Local if job.profile.protocol in LOCAL else HTTP)(job.profile)
    pool = ThreadPoolExecutor(max_workers=cfg["concurrency"]) if cfg["concurrency"] > 1 else None
    stop = threading.Event()
    indices = iter(range(total))

    def worker():
        # Only one outstanding request per slot. Avoid pre-queuing the rest of a large data set.
        while not stop.is_set():
            i = next(indices, None)
            if i is None:
                return
            try:
                rows.append(measure(client, job.cases[i % count], i + warmup + 1, i % count, cfg))
            except BaseException:
                stop.set()
                raise

    try:
        for i in range(warmup):
            client.request(i + 1, job.cases[i % count]["input"], cfg["max_tokens"], cfg["timeout"])
        start = time.monotonic()
        if pool is None:
            worker()
        else:
            tasks = [pool.submit(worker) for _ in range(cfg["concurrency"])]
            for task in as_completed(tasks):
                task.result()
        elapsed = time.monotonic() - start
        metrics = summary(rows, elapsed)
        metrics["peak_in_flight"] = peak_overlap(rows) if pool else 1
        result.update(metrics=metrics, elapsed_s=elapsed, verdict="pass", exit_code=0)
        if metrics["mismatches"]:
            result.update(verdict="fail", exit_code=1, reason="output assertion failed")
    except EngineError as exc:
        result.update(verdict="error", exit_code=2, reason=str(exc))
    except KeyboardInterrupt:
        result.update(verdict="interrupted", exit_code=130, reason="interrupted")
    finally:
        stop.set()
        client.close()
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    if pool:
        for row in rows:
            row.pop("_interval", None)
    rows.sort(key=lambda r: r["id"])
    return result


def describe(data):
    m = data["metrics"]
    lines = [
        f"{m['requests']} requests",
        f"P95 {m['p95_ms']:.4g} ms",
        f"{m['requests_per_s']:.4g} requests/s",
    ]
    if "first_chunk_p95_ms" in m:
        lines.append(f"first chunk P95 {m['first_chunk_p95_ms']:.4g} ms")
    if "tokens_per_s" in m:
        lines.append(f"{m['tokens_per_s']:.4g} output tokens/s")
    if m["assertions"]:
        lines.append(f"{m['assertions'] - m['mismatches']}/{m['assertions']} outputs matched")
    return ", ".join(lines)
