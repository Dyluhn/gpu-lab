"""A pinned performance contract. Workload names and overlap between goals are user-defined."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from gpu_lab.engines.profile import read_file, text

KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
LIVE = {
    "p50_ms": "lower",
    "p95_ms": "lower",
    "p99_ms": "lower",
    "first_chunk_p95_ms": "lower",
    "requests_per_s": "higher",
    "tokens_per_s": "higher",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(table, required, optional=(), *, name):
    require(isinstance(table, dict), f"{name} must be an object or table")
    if missing := set(required) - table.keys():
        raise ValueError(f"{name} needs {min(missing)}")
    if extra := table.keys() - set(required) - set(optional):
        raise ValueError(f"unknown {name} key {min(extra)}")


def label(value, name):
    require(text(value) and len(value) <= 160, f"{name} requires a short, printable string")
    return value


def key(name):
    require(isinstance(name, str) and KEY.fullmatch(name), "use short alphanumeric names with - or _")
    return name


def names(items, choices, name, *, empty=False):
    require(
        isinstance(items, list)
        and (empty or items)
        and all(isinstance(k, str) and k in choices for k in items)
        and len(items) == len(set(items)),
        f"{name} must list distinct declared names",
    )


def positive(value, name, *, zero=False):
    require(
        type(value) in (int, float) and math.isfinite(value) and (value >= 0 if zero else value > 0),
        f"{name} must be finite and {'nonnegative' if zero else 'positive'}",
    )
    return value


def integer(value, low, high, name):
    require(type(value) is int and low <= value <= high, f"{name} must be an integer in {low}..{high}")
    return value


def digest(value):
    data = json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(read_file(path)).hexdigest()


def validate_record(values, name):
    require(isinstance(values, dict) and 0 < len(values) <= 40, f"set {name} to a nonempty table")
    for k, v in values.items():
        key(k)
        require(
            type(v) in (bool, int) or text(v) and len(v) <= 160,
            f"{name} values need strings, integers or flags",
        )


def validate_policy(cfg):
    integer(cfg["pairs"], 2, 50, "pairs")
    require(cfg["pairs"] % 2 == 0, "choose an even number of pairs to balance order")
    for k in ("min_gain_pct", "max_regression_pct", "max_drift_pct"):
        require(positive(cfg[k], k, zero=k != "min_gain_pct") < 100, f"{k} must be below 100")


def thresholds(plan, name, metric):
    w = plan["workloads"][name]
    return (
        w.get("min_gain_pct", plan["min_gain_pct"]),
        w.get("limits", {}).get(metric, plan["max_regression_pct"]),
    )


def metrics(workload):
    return [workload["metric"], *workload.get("guards", [])]


@dataclass
class Suite:
    path: Path
    cfg: dict
    sha: str
    baseline: dict
    models: dict

    @property
    def workloads(self):
        return self.cfg["workloads"]

    @property
    def live(self):
        return self.cfg["source"] == "engine"

    @property
    def root(self):
        return self.path.parent

    def target(self, goal=None):
        goal = self.cfg["goal"] if goal is None else goal
        require(goal in self.cfg["goals"], "unknown goal, choose " + ", ".join(self.cfg["goals"]))
        return goal

    def describe(self, goal=None):
        goal = self.target(goal)
        cfg = self.cfg
        return {
            "schema": 1,
            "kind": "performance",
            "suite_sha256": self.sha,
            **{
                k: cfg[k]
                for k in (
                    "name",
                    "source",
                    "synthetic",
                    "identity",
                    "baseline",
                    "pairs",
                    "min_gain_pct",
                    "max_regression_pct",
                    "max_drift_pct",
                    "directions",
                    "goals",
                    "require_lean",
                )
            },
            "goal": goal,
            "targets": cfg["goals"][goal],
            "workloads": {
                name: {k: v for k, v in w.items() if k not in {"cases", "profile", "variants"}}
                for name, w in self.workloads.items()
            },
            "order": [
                ["baseline", "candidate"] if i % 2 == 0 else ["candidate", "baseline"]
                for i in range(cfg["pairs"])
            ],
        }


def load(path: Path) -> Suite:
    if path.is_dir():
        path = path / "performance.toml"
    path = path.resolve(strict=True)
    cfg = tomllib.loads(read_file(path).decode("utf-8"))
    fields(
        cfg,
        {
            "schema",
            "name",
            "identity",
            "baseline",
            "source",
            "pairs",
            "min_gain_pct",
            "max_regression_pct",
            "directions",
            "goals",
            "goal",
            "workloads",
        },
        {"synthetic", "max_drift_pct", "require_lean", "calibration", "device"},
        name="suite",
    )
    integer(cfg["schema"], 1, 1, "schema")
    for k in ("name", "baseline"):
        label(cfg[k], k)
    validate_record(cfg["identity"], "identity")
    require(cfg["source"] in ("engine", "paired"), "source must be engine or paired")
    for k in ("synthetic", "require_lean"):
        require(type(cfg.setdefault(k, False)) is bool, f"{k} must be a boolean")
    cfg.setdefault("max_drift_pct", 10)
    validate_policy(cfg)
    dirs, jobs, goals = cfg["directions"], cfg["workloads"], cfg["goals"]
    for items, name in ((dirs, "directions"), (jobs, "workloads"), (goals, "goals")):
        require(isinstance(items, dict) and 0 < len(items) <= 128, f"declare 1..128 {name}")
        for k in items:
            key(k)
    for k, v in dirs.items():
        require(v in ("higher", "lower"), f"{k} direction must be higher or lower")
        if k in LIVE or k == "step_ms":
            require(v == LIVE.get(k, "lower"), f"wrong direction for {k}")
    for goal, group in goals.items():
        names(group, jobs, f"goals.{goal}")
    require(isinstance(cfg["goal"], str) and cfg["goal"] in goals, "goal must name a declared group")
    require("device" not in cfg or cfg["source"] == "engine", "device selection requires live engines")
    used = set()
    for name, w in jobs.items():
        if cfg["source"] == "paired":
            fields(
                w,
                {"metric", "oracle", "conditions", "max_error"},
                {"guards", "model", "variants", "limits", "min_gain_pct"},
                name=name,
            )
            validate_record(w["conditions"], f"{name}.conditions")
            label(w["oracle"], "oracle")
            positive(w["max_error"], "max_error", zero=True)
            require("variants" not in w or "model" in w, f"{name} variants require a step model")
        else:
            fields(
                w,
                {"metric", "profile", "cases", "concurrency"},
                {"guards", "repeat", "warmup", "max_tokens", "timeout", "limits", "min_gain_pct"},
                name=name,
            )
            for p in ("profile", "cases"):
                label(w[p], p)
        require(isinstance(w["metric"], str) and w["metric"] in dirs, f"{name} needs a declared primary metric")
        names(w.get("guards", []), dirs, f"{name}.guards", empty=True)
        require(w["metric"] not in w.get("guards", []), f"{name} repeats the primary metric")
        if "min_gain_pct" in w:
            require(positive(w["min_gain_pct"], "min_gain_pct") < 100, "min_gain_pct must be below 100")
        if "limits" in w:
            fields(w["limits"], set(), metrics(w), name=f"{name} regression limits")
            for metric, limit in w["limits"].items():
                require(positive(limit, metric, zero=True) < 100, "regression limits must be below 100")
        used.update(metrics(w))
    require(used == dirs.keys(), "every declared metric must be used")
    hashes, baseline, models = {}, {}, {}
    if cfg["source"] == "engine":
        from gpu_lab.perf.live import prepare_arm

        require(used <= LIVE.keys(), "live suites require engine metrics")
        baseline, hashes = prepare_arm(path.parent, cfg)
    if "calibration" in cfg or any("model" in w for w in jobs.values()):
        from gpu_lab.perf.gaps import prepare_models

        models, hashes["calibration"] = prepare_models(path.parent, cfg)
    signature = digest({"contract": cfg, "files": hashes})
    return Suite(path, cfg, signature, baseline, models)
