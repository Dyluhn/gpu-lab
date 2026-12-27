"""Translate a strict TOML project into a sequence of GPU Lab invocations.

Only known options can become arguments. A project cannot embed a shell command.
Live feedback steps can run trusted worker files and require a device selection.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from gpu_lab.calibrate.run import pci_address
from gpu_lab.contract.engine import runner, spec
from gpu_lab.contract.engine.metrics import load_map
from gpu_lab.hardware import BACKENDS
from gpu_lab.modelshape import load_shape
from gpu_lab.sol.ceilings import load_ceilings
from gpu_lab.sol.model import bits_per_class, check_workload, sol, workload_from_options
from gpu_lab.trace.analyzer import available_presets, load_categories
from gpu_lab.tuning.search_space import load_search_space

SCHEMA = 1
MODEL = {"config", "machine", "compute_dtype", "tp", "bits", "card"}
DEVICE = {"backend", "device", "expect_pci", "idle_mib", "timeout", "lock"}
REQUIRED = {
    "perf": {"suite", "candidate"},
    "engine": {"profile", "cases"},
    "compile": {"backend"},
    "verify": {"device"},
    "sol": {"phase", "batch", "context", "config", "machine", "compute_dtype"},
    "trace": {"path"},
    "kld": {"reference", "candidate"},
    "contract": {"url", "model", "contract"},
    "probe": {"device"},
    "calibrate": {"device"},
    "feedback": {"device", "baseline"},
    "lds": {"path"},
    "tune": {"space"},
}
OPTIONS = {
    "perf": {"goal", "build", "lean", "store"},
    "engine": DEVICE | {"warmup", "repeat", "concurrency", "max_tokens"},
    "compile": {"targets", "blocks", "source", "kernel"},
    "verify": DEVICE | {"probe_only", "performance", "seconds"},
    "sol": MODEL | {"chunk", "dispatches", "graph", "spec_depth", "step_ms"},
    "trace": {"steps", "categories", "copies"},
    "kld": set(),
    "contract": MODEL
    | {"metrics_map", "only", "max_num_seqs", "max_model_len", "spec_depth", "project_link_gbps"},
    "probe": DEVICE,
    "calibrate": DEVICE | {"seconds"},
    "feedback": DEVICE | {"runner", "candidate", "pairs", "margin_pct", "args", "machine"},
    "lds": {"max_lds", "dynamic_lds"},
    "tune": set(),
}
LIMITS = {
    "engine": {"max_p50_ms", "max_p95_ms", "max_p99_ms", "max_first_chunk_p95_ms",
               "min_requests_per_s", "min_tokens_per_s"},
    "sol": {"max_floor_ms"},
    "trace": {"min_busy_pct", "max_step_ms"},
    "kld": {"max_kld_mean", "max_kld_p99", "min_top1_agreement"},
    "tune": {"min_valid_configurations"},
}
POSITIVE_INTS = {"tp", "batch", "context", "chunk", "steps", "pairs", "max_lds", "max_model_len", "max_num_seqs",
                 "repeat", "concurrency", "max_tokens"}
NONNEGATIVE_INTS = {"dispatches", "spec_depth", "idle_mib", "dynamic_lds", "warmup"}
POSITIVE_NUMBERS = {"step_ms", "timeout", "seconds", "margin_pct", "project_link_gbps"}
FILES = {"suite", "config", "machine", "path", "copies", "reference", "candidate", "baseline", "runner", "space",
         "profile", "cases", "source"}


@dataclass(frozen=True)
class Step:
    name: str
    tool: str
    argv: tuple[str, ...]
    limits: dict[str, float]

    @property
    def folder(self) -> Path:
        return Path("steps") / self.name


@dataclass(frozen=True)
class Plan:
    path: Path
    title: str
    synthetic: bool
    digest: str
    steps: tuple[Step, ...]


def reject_unknown(table, allowed, label):
    if not isinstance(table, dict):
        raise TypeError(f"{label} must be a table")
    extra = table.keys() - set(allowed)
    if extra:
        raise ValueError(f"{label}: unknown key {min(extra)!r}")


def text(value):
    return isinstance(value, str) and value.strip() and all(c.isprintable() for c in value)


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate_types(options):
    for key, value in options.items():
        if key in POSITIVE_INTS | NONNEGATIVE_INTS:
            minimum = int(key in POSITIVE_INTS)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")
        elif key in POSITIVE_NUMBERS:
            if not number(value) or value <= 0:
                raise ValueError(f"{key} must be a finite positive number")
        elif key in {"graph", "probe_only", "performance", "lean"}:
            if type(value) is not bool:
                raise ValueError(f"{key} must be true or false")
        elif key == "blocks":
            if not isinstance(value, list) or not value or not all(type(n) is int for n in value):
                raise ValueError("blocks must be a nonempty list of integers")
        elif key == "bits":
            if not isinstance(value, dict) or not value or not all(number(v) for v in value.values()):
                raise ValueError("bits must be a table of tensor classes and numbers")
            bits_per_class(value)
        elif key in {"args", "only", "lock", "targets"}:
            if not isinstance(value, list) or not value or not all(text(v) for v in value):
                raise ValueError(f"{key} must be a nonempty array of strings")
        elif not text(value):
            raise ValueError(f"{key} must be a nonempty string")
    if options.get("pairs", 2) > 50 or options.get("margin_pct", 2) >= 100:
        raise ValueError("expected pairs <= 50 and margin_pct < 100")
    if options.get("graph") and "dispatches" not in options:
        raise ValueError("graph requires dispatches for the graph replay floor")
    if "card" in options and options.get("tp", 1) != 1:
        raise ValueError("card requires tp = 1")


def check_limits(tool, limits, options):
    reject_unknown(limits, LIMITS.get(tool, set()), "limits")
    for key, value in limits.items():
        if not number(value) or value < 0:
            raise ValueError(f"{key} must be a finite nonnegative number")
        if key == "min_top1_agreement" and value > 1 or key == "min_busy_pct" and value > 100:
            raise ValueError(f"{key} is outside its range")
        if key == "max_step_ms" and "steps" not in options:
            raise ValueError("max_step_ms requires the trace's step count (steps)")
        if key == "min_valid_configurations" and type(value) is not int:
            raise ValueError(f"{key} must be an integer")


def check_selection(options):
    """Validate the syntax offline. The guard must recheck the live topology."""
    names = options["device"].lower().split(",")
    if "backend" in options and options["backend"] not in BACKENDS:
        raise ValueError("backend must be amd, nvidia or intel")
    if len(names) > 1 and options.get("backend") in {"nvidia", "intel"}:
        raise ValueError("NVIDIA and Intel jobs support one device")
    pins = options.get("expect_pci", "").lower().split(",") if "expect_pci" in options else None
    if pins and len(pins) != len(names):
        raise ValueError("expect_pci must have one address for each requested device")
    try:
        for name in names:
            if not re.fullmatch(r"0|[1-9][0-9]*", name):
                pci_address(name)
        for pin in pins or []:
            pci_address(pin)
    except argparse.ArgumentTypeError as e:
        raise ValueError(f"{e}. Choose an idle card from 'gpu-lab devices'") from e
    if len(names) != len(set(names)) or pins and len(pins) != len(set(pins)):
        raise ValueError("device selection must contain distinct devices")
    if pins and any(":" in name and name != pin for name, pin in zip(names, pins, strict=True)):
        raise ValueError("device and expect_pci disagree")


def resolve_inputs(tool, options, root, out, calibrations):
    """Resolve paths before starting any workload, including earlier calibration references."""
    generated = False
    if "device" in options:
        check_selection(options)
        if tool in {"verify", "engine"} and "," in options["device"]:
            raise ValueError(f"{tool} requires one GPU")
    if tool == "verify" and options.get("probe_only") and options.get("performance"):
        raise ValueError("probe_only and performance cannot be combined")
    for key in sorted(FILES & options.keys()):
        value = options[key]
        if key == "machine" and value.startswith("@"):
            name = value[1:]
            if name not in calibrations:
                raise ValueError(f"machine {value!r} must name an earlier calibrate step")
            options[key] = str(out / "steps" / name / "results/machine.json")
            generated = True
            continue
        path = (root / value).absolute()
        if not path.is_file() and not (tool == "trace" and key == "path" and path.is_dir()):
            raise ValueError(f"{key}: input not found: {path}")
        options[key] = str(path)
    if "lock" in options:
        options["lock"] = [str(root / lock) for lock in options["lock"]]
    if tool == "perf":
        from gpu_lab.perf import store
        from gpu_lab.perf.paired import prepare_source
        from gpu_lab.perf.suite import load as load_suite

        suite = load_suite(Path(options["suite"]))
        goal = suite.target(options.get("goal"))
        source = prepare_source(suite, Path(options["candidate"]), list(suite.workloads), False,
                                options.get("build"), goal=goal)
        if source.label == suite.cfg["baseline"]:
            raise ValueError("candidate and baseline must have different build IDs")
        history = suite.root / "runs/performance"
        if "store" in options:
            history = (root / options["store"]).absolute()
            options["store"] = str(history)
        store.state_of(suite, history)
        return suite.cfg["synthetic"]
    if tool == "sol":
        shape = load_shape(options["config"])
        workload = workload_from_options(options)
        check_workload(workload)
        if not generated:
            ceilings = load_ceilings(options["machine"], card=options.get("card"))
            sol(shape, options.get("bits", {}), ceilings, workload)
    elif tool == "compile":
        from gpu_lab.hardware import compiler

        if options["backend"] not in BACKENDS:
            raise ValueError("backend must be amd, nvidia or intel")
        compiler.plan(argparse.Namespace(backend=options["backend"], target=options.get("targets"),
                                         source=Path(options["source"]) if "source" in options else None,
                                         kernel=options.get("kernel"), blocks=options.get("blocks")))
    elif tool == "engine":
        from gpu_lab.engines import guarded
        from gpu_lab.engines.runner import DEFAULTS, prepare

        job = prepare(Path(options["profile"]), Path(options["cases"]),
                      **{k: v for k, v in options.items() if k in DEFAULTS})
        guarded.validate(job, **{k: options[k] for k in (DEVICE - {"timeout"}) & options.keys()})
    elif tool == "trace":
        if "categories" in options:
            value = options["categories"]
            if value not in available_presets():
                options["categories"] = str(root / value)
            load_categories(options["categories"])
        if "copies" in options and not Path(options["path"]).is_file():
            raise ValueError("copies requires one kernel CSV file")
    elif tool == "contract":
        url = urlsplit(options["url"])
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("url must be an HTTP(S) server root without credentials, query or fragment")
        if url.port == 0 or any(c.isspace() for c in options["url"]):
            raise ValueError("invalid server address or port")
        if invalid := set(options.get("only", [])) - set(spec.CHECKS):
            raise ValueError(f"unknown check {min(invalid)!r}")
        for key, folder, suffix in (("contract", "contracts", ".yaml"), ("metrics_map", "metrics_maps", ".json")):
            if key in options:
                value = runner.preset(options[key], folder, suffix)
                options[key] = str(root / value)
        if "machine" in options and not {"config", "compute_dtype"} <= options.keys():
            raise ValueError("machine requires config and compute_dtype")
        if "machine" not in options and {"card", "compute_dtype", "bits", "project_link_gbps"} & options.keys():
            raise ValueError("pricing a serving contract requires machine and config")
        if "project_link_gbps" in options and options.get("tp", 1) < 2:
            raise ValueError("project_link_gbps requires tp >= 2")
        if generated:
            spec.load(options["contract"])
            load_map(options.get("metrics_map"))
            load_shape(options["config"])
    elif tool == "feedback":
        executables = ["runner"] if "runner" in options else [k for k in ("baseline", "candidate") if k in options]
        for key in executables:
            if not os.access(options[key], os.X_OK):
                raise ValueError(f"{key}: expected an executable worker")
    elif tool == "tune":
        load_search_space(options["space"])
    elif tool == "kld":
        formats = {Path(options[key]).suffix == ".npz" for key in ("reference", "candidate")}
        if len(formats) != 1:
            raise ValueError("expected two JSONL files or two NPZ files")
    return generated


def arguments(tool, options, destination):
    """Use the same commands as an interactive run. The workflow owns all destinations."""
    if tool == "perf":
        argv = ["perf", "check", options.pop("suite"), "--json"]
    elif tool in {"calibrate", "compile", "verify"}:
        argv = [tool, "--out", str(destination / "results")]
        if tool == "compile":
            argv.append("--json")
    elif tool in {"feedback", "probe"}:
        argv = ["feedback", "run" if tool == "feedback" else tool, "--out", str(destination / "results")]
    elif tool == "contract":
        argv = ["contract", "run", "--out", str(destination / "results")]
    elif tool == "engine":
        argv = ["engine", "--json"]
        if "device" in options:
            argv.extend(["--out", str(destination / "results")])
    elif tool == "kld":
        return [
            "kld",
            "--backend",
            "saved",
            "--reference-logprobs",
            options["reference"],
            "--candidate-logprobs",
            options["candidate"],
        ]
    elif tool == "trace":
        argv = ["trace", options.pop("path"), "--format", "csv"]
    elif tool == "lds":
        argv = ["lds", options.pop("path"), "--json"]
    elif tool == "tune":
        argv = ["tune", "--output", str(destination / "result.json")]
    else:
        argv = ["sol", "--json"]
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        if key == "bits":
            argv += [flag, *(f"{name}={bits}" for name, bits in value.items())]
        elif key in {"args", "lock"}:
            argv.extend(f"--{key.removesuffix('s')}={item}" for item in value)
        elif key == "targets":
            argv.extend(f"--target={item}" for item in value)
        elif key == "blocks":
            argv += [flag, *map(str, value)]
        elif key == "only":
            argv += [flag, *value]
        elif key in {"graph", "probe_only", "performance", "lean"}:
            if value:
                argv.append(flag)
        else:
            argv.append(f"{flag}={value}")
    return argv


def load(path: Path, out: Path) -> Plan:
    path = path.resolve(strict=True)
    raw = path.read_bytes()
    project = tomllib.loads(raw.decode("utf-8"))
    reject_unknown(project, {"schema", "name", "synthetic", "model", "steps"}, "workflow")
    if type(project.get("schema")) is not int or project["schema"] != SCHEMA:
        raise ValueError(f"expected schema = {SCHEMA}")
    title = project.get("name", path.stem)
    synthetic = project.get("synthetic", False)
    if not text(title) or type(synthetic) is not bool:
        raise ValueError("expected a nonempty name and a boolean synthetic flag")
    model = project.get("model", {})
    reject_unknown(model, MODEL, "model")
    validate_types(model)
    records = project.get("steps")
    if not isinstance(records, dict) or not records:
        raise ValueError("expected one or more [steps.NAME] tables")
    steps, calibrations = [], set()
    for name, raw_step in records.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name) or not isinstance(raw_step, dict):
            raise ValueError(f"expected a [steps.NAME] table with a short alphanumeric name, got {name!r}")
        tool = raw_step.get("tool")
        if not isinstance(tool, str) or tool not in REQUIRED:
            raise ValueError(f"steps.{name}: expected tool from {', '.join(REQUIRED)}")
        try:
            reject_unknown(raw_step, REQUIRED[tool] | OPTIONS[tool] | {"limits", "tool"}, tool)
            options = {**(model if tool in {"sol", "contract"} else {}), **raw_step}
            limits = options.pop("limits", {})
            options.pop("tool")
            if missing := REQUIRED[tool] - options.keys():
                raise ValueError(f"missing {min(missing)}")
            validate_types(options)
            check_limits(tool, limits, options)
            generated = resolve_inputs(tool, options, path.parent, out, calibrations)
            if tool == "perf":
                if name != next(reversed(records)):
                    raise ValueError("place the performance decision after every prerequisite check")
                synthetic = synthetic or generated
            argv = arguments(tool, options, out / "steps" / name)
            if tool == "contract" and not generated:
                runner.inputs(runner.build_parser().parse_args(argv[1:]))
            if tool == "calibrate" or tool == "verify" and options.get("performance"):
                calibrations.add(name)
            steps.append(Step(name, tool, tuple(argv), limits))
        except (ValueError, OSError, OverflowError, TypeError, KeyError) as e:
            raise ValueError(f"steps.{name}: {e}") from e
    if model and not any(step.tool in {"sol", "contract"} for step in steps):
        raise ValueError("unused [model] defaults require a sol or contract step")
    return Plan(path, title, synthetic, hashlib.sha256(raw).hexdigest(), tuple(steps))
