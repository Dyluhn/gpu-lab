"""Single-model Radiance capture, offline diagnostics and KL score parity."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from copy import deepcopy
from pathlib import Path
from statistics import median

import yaml

from gpu_lab.feedback.judge import Case, Trial, judge, order
from gpu_lab.feedback.session import file_record, load_object, save
from gpu_lab.radiance.feedback import SUMMARY, overlay, verify_loader
from gpu_lab.radiance.feedback_arrival import breakdown, observations
from gpu_lab.radiance.feedback_parity import compare_outputs
from gpu_lab.radiance.feedback_profile import rank_profile
from gpu_lab.radiance.feedback_quality import (
    compare_origin,
    compare_rows,
    reference_files,
    scores,
    teacher_identity,
    write_origin,
)


def model_record(path: Path):
    """A cheap file identity for the iteration loop, explicitly distinct from a full digest."""
    size = path.stat().st_size
    if not path.is_file() or not size:
        raise ValueError(f"expected a nonempty local model at {path}")
    h = hashlib.sha256()
    n = 1024 * 1024
    with path.open("rb") as stream:
        h.update(stream.read(n))
        if size > n:
            stream.seek(max(n, size - n))
            h.update(stream.read(n))
    st = path.stat()
    return {
        "path": str(path),
        "bytes": size,
        "inode": st.st_ino,
        "mtime_ns": st.st_mtime_ns,
        "ctime_ns": st.st_ctime_ns,
        "edge_sha256": h.hexdigest(),
    }


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value):
            raise ValueError("duplicate YAML keys in the local model configuration")
        return mapping


def config(path, ranks=1):
    """Accept one local deployment with no mode selected. Never invoke the original YAML."""
    try:
        data = yaml.load(path.read_text(), Loader=_ConfigLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid Radiance YAML in {path}: {exc}") from exc
    cards = list(range(ranks))
    if (
        not isinstance(data, dict)
        or set(data) - {"server", "cards", "memory", "models", "scheduler"}
        or data.get("cards") != cards
        or any(type(d) is not int for d in data["cards"])
        or not isinstance(data.get("models"), dict)
        or len(data["models"]) != 1
        or not isinstance(data.get("server"), dict)
        or not isinstance(data.get("memory", {}), dict)
    ):
        raise ValueError(f"need one local model with cards: {cards} under the selected device mask")
    if data.get("scheduler"):
        raise ValueError("remove the server scheduler from the offline model configuration")
    model = next(iter(data["models"].values()))
    if not isinstance(model, dict) or type(model.get("tp")) is not int or model["tp"] != ranks or "cards" in model:
        raise ValueError(f"expected a single tp: {ranks} model without card overrides")
    for key in model:
        if not re.fullmatch(r"[a-z][a-z0-9-]*", key) or key.startswith(
            ("diagnose", "kld-", "calib-", "autodiagnose", "profile-", "prefix-cache-save", "prefix-cache-load")
        ):
            raise ValueError(f"remove mode or output setting {key} from the source config")
    home, weights = Path(data["server"]["radiance-home"]), Path(model["model"])
    if not home.is_absolute() or not weights.is_absolute():
        raise ValueError("provide absolute radiance-home and model paths")
    if not (home / "kernels/libref.so").is_file():
        raise ValueError(f"missing kernel library directory or reference plugin in {home}")
    # Only carry the placement, memory and model properties through. The engine
    # always receives a new file with an explicit offline mode and a loopback host.
    cfg = {
        "server": {"radiance-home": str(home), "log": "debug", "host": "127.0.0.1"},
        "cards": cards,
        "memory": data.get("memory", {}),
        "models": {"offline": model},
    }
    return cfg, home.resolve(strict=True), weights.resolve(strict=True)


def thermal_check(report, pci):
    if report.get("verdict") != "valid" or report.get("problems"):
        raise ValueError(f"invalid diagnostic measurement: {report.get('problems')}")
    engine = report["engine"]
    addresses = pci.split(",")
    if engine["backend"] != "device" or engine["tp"] != len(addresses) or len(engine["devices"]) != len(addresses):
        raise ValueError("diagnostic run did not use the requested number of devices")
    # The thermal report sorts by BDF. HIP rank order is checked separately at startup.
    if sorted(item["bdf"].lower() for item in report["thermal"]["cards"]) != sorted(addresses):
        raise ValueError("diagnostic report did not confirm all selected PCI addresses")


def diagnose(report, arm, args):
    """Keep per-stream latency, TTFT and arrival interference separate. Check all token IDs."""
    trial = Trial(arm, [])
    workload = report["workload"]
    runs = workload["runs"]
    if (
        runs != args.runs
        or workload["tokens"] != args.tokens
        or not workload["fingerprint"]
        or not report["categories"]
    ):
        raise ValueError("unexpected diagnostic workload")
    if any("--profile-ops is on" in warning for warning in report["warnings"]):
        raise ValueError("cannot use profile-ops for a performance comparison")
    trial.evidence.update(
        stability=report["stability"], warnings=report["warnings"], fingerprint=workload["fingerprint"]
    )
    tokens = {}

    def add(name, phases, times, repeats=1):
        if len(phases) != runs * repeats or len(times) != len(phases):
            raise ValueError(f"{name}: expected {runs * repeats} measurements")
        answers = []
        for phase in phases:
            req = phase["requests"]
            if (
                not req["count"]
                or req["ok"] != req["count"]
                or req["cached_prompt_tokens"] != 0
                or len(req["outputs"]) != req["count"]
                or not all(req["outputs"])
            ):
                raise ValueError(f"{name}: failed requests, missing tokens or cached prompts")
            answers.append(req["outputs"])
        if not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError(f"{name}: invalid times")
        tokens[name] = answers
        latency = median(times)
        spread = max(abs(t - latency) for t in times) * 100 / latency if runs >= 3 else None
        trial.cases.append(Case(name, latency, workload["fingerprint"], spread, details={"samples_us": times}))

    for cat in report["categories"]:
        phases = cat["runs"]
        add(
            f"decode {cat['category']} per step",
            phases,
            [p["counters"]["ms_per_decode_step"] * 1000 for p in phases],
            cat["prompts"],
        )
    for point in report["concurrency"]:
        phases = point.get("runs", [])
        if not phases:
            trial.gaps.append(f"skipped concurrency {point['streams']}")
            continue
        add(
            f"decode {point['streams']} streams per token per stream",
            phases,
            [1e6 / p["requests"]["stream_tok_s"]["p50"] for p in phases],
        )
    for point in report["prefill"]:
        phases = point.get("runs", [])
        if not phases:
            trial.gaps.append(f"skipped prefill {point['requested_tokens']}")
            continue
        add(
            f"prefill {point['requested_tokens']} requested tokens TTFT",
            phases,
            [1000 * p["requests"]["ttft_ms"]["p50"] for p in phases],
        )
    if {p["streams"] for p in report["concurrency"]} != set(args.concurrency):
        trial.gaps.append("missing requested concurrency")
    if {p["requested_tokens"] for p in report["prefill"]} != set(args.prefill):
        trial.gaps.append("missing requested prefill")
    arriving = (report["interference"] or {}).get("runs", [])
    if arriving:
        add("arrival TTFT", [r["phase"] for r in arriving], [1000 * r["arrival_ttft_ms"] for r in arriving])
        trial.evidence["arrivals"] = observations(report)
    else:
        trial.gaps.append("missing arrival interference measurement")
    trial.evidence["output_sha256"] = hashlib.sha256(json.dumps(tokens, sort_keys=True).encode()).hexdigest()
    return trial


def yaml_config(cfg):
    # Keep short lists inline. Radiance's configuration reader handles a subset of YAML.
    return yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None, width=10000)


def clean_environment(env, home):
    for key in list(env):
        if key.startswith("RADIANCE_"):
            del env[key]
    env["RADIANCE_HOME"] = str(home)


def capture_result(log: str, fixture: Path):
    recorded = re.findall(r"^recorded (\d+) case\(s\) to (.*)$", log, re.MULTILINE)
    summary = SUMMARY.findall(log)
    if len(recorded) != 1 or len(summary) != 1 or recorded[0][1] != str(fixture):
        raise ValueError("missing or ambiguous fixture recording report")
    checked, passed, failed, skipped, diverged, capped = map(int, summary[0][:6])
    count = int(recorded[0][0])
    result = {"recorded": count, "skipped": skipped, "capped": capped, "checked": checked}
    if failed or diverged or passed != checked:
        return dict(result, verdict="failed", reason="failed checks while recording")
    if count:
        result["fixture"] = file_record(fixture)
    if skipped or not count:
        gaps = [
            line.strip().replace("--max-bytes", "--max-mib")[:300]
            for line in log.splitlines()
            if re.search(r"\)\s+x\d+$|oracle refused:|no oracle exists|MiB budget", line)
        ]
        reason = gaps[0] if gaps else "no recorded reference for this operation. Check graph fusion and loaded schemas"
        return dict(result, verdict="incomplete", reason=reason, issues=gaps)
    return dict(result, verdict="recorded", reason="seeded reference fixture recorded, replay required")


class Model:
    """Cases come from the loaded engine's own graph. No architecture registry lookup."""

    def __init__(self, args, path):
        self.a, self.path = args, path
        ranks = len(args.device.split(","))
        self.cfg, self.home, self.weights = config(args.config, ranks)
        if args.rank is not None and (args.rank < 0 or not (args.trace or args.mode == "profile")):
            raise ValueError("use a nonnegative --rank for profile or for capture from --trace")
        if args.mode == "profile" and (ranks > 1 and args.rank is None or (args.rank or 0) >= ranks):
            raise ValueError("select one --rank in the profile's device group")
        if args.kld_top and args.mode != "record":
            raise ValueError("--kld-top applies to record")
        if args.corpus and args.mode == "score":
            raise ValueError("score uses the reference corpus, remove --corpus")
        self.identity = model_record(self.weights)
        self.model = self.cfg["models"]["offline"]
        self.capture = args.mode == "capture"
        self.runtime = args.runtime.resolve(strict=True)
        if not os.access(self.runtime, os.X_OK):
            raise ValueError("expected an executable runtime (rad-kbench for capture, radiance otherwise)")
        self.files = {"runtime": file_record(self.runtime), "config": file_record(args.config)}
        for p in sorted(self.home.glob("*/*.so")):
            self.files[str(p.relative_to(self.home))] = file_record(p)
        self.compare = args.candidate is not None
        if self.compare:
            if args.mode not in {"score", "bench"} or not args.library or not re.fullmatch(r"[\w-]+", args.library):
                raise ValueError("substitution is supported for score and bench with --library")
            if args.library == "libref" or "kernels/" + args.library + ".so" not in self.files:
                raise ValueError("choose an existing device kernel library")
            self.files["candidate"] = file_record(args.candidate)
            if not args.dry_run:
                overlay(self.home, args.candidate.resolve(strict=True), args.library, path / "candidate-home")
        elif args.library:
            raise ValueError("use --library only with --candidate")
        if args.corpus:
            self.files["corpus"] = file_record(args.corpus)
        if args.mode == "record" and not args.corpus:
            raise ValueError("record requires a JSONL --corpus of prompts")
        if args.mode == "score":
            if not args.reference:
                raise ValueError("score requires --reference with a completed kld.json and probability files")
            files, self.ref = reference_files(args.reference)
            self.origin = compare_origin(args.reference, files, self.teacher(args.selected_pci))
            self.files.update(files)
        elif args.reference:
            raise ValueError("--reference applies to score")
        self.choice = None
        if args.trace:
            if args.op or not self.capture:
                raise ValueError("choose --trace or --op for capture")
            from gpu_lab.radiance.feedback_impact import ranked

            result = ranked(args.trace, args.rank, 1, args.source, args.registry)
            if not result["top"]:
                raise ValueError(result["reason"])
            self.choice = result["top"][0]
            args.op = self.choice["op"]
            for name in ("trace", "source", "registry"):
                if path_arg := getattr(args, name):
                    self.files[name] = file_record(path_arg)
        elif args.source or args.registry:
            raise ValueError("--source and --registry require --trace")
        if self.capture:
            if args.corpus or not args.op or not re.fullmatch(r"\w+", args.op):
                raise ValueError("capture needs one --op prefix from the model graph and no corpus")
            if args.kernels:
                names = args.kernels.split(":")
                if "libref" not in names or any(
                    not re.fullmatch(r"[\w-]+", name) or "kernels/" + name + ".so" not in self.files for name in names
                ):
                    raise ValueError("--kernels needs a colon-separated list of installed plugins including libref")
            if args.oracle and (
                not re.fullmatch(r"[\w-]+", args.oracle)
                or "kernels/" + args.oracle + ".so" not in self.files
                or (args.kernels and args.oracle not in args.kernels.split(":"))
            ):
                raise ValueError("--oracle must name an installed host reference in the selected plugins")
        elif args.op or args.kernels or args.oracle:
            raise ValueError("--op, --oracle and --kernels apply to fixture capture")
        self.order = order(args.pairs if args.mode == "bench" else 1, self.compare)
        self.trials = []
        self.first = None

    def teacher(self, pci):
        return teacher_identity(self.model, self.files, self.identity, pci)

    def argv(self, arm, label):
        if self.capture:
            cmd = [
                self.runtime,
                "--home",
                self.home,
                "-m",
                self.weights,
                "--record",
                self.path / "model.rkb",
                "--report",
                self.path / label / "report.md",
                "--max-cases",
                self.a.max_cases,
                "--max-bytes",
                self.a.max_mib,
                "--op",
                self.a.op,
                "--max-tok",
                self.a.max_tok,
                "--max-ctx",
                self.model["max-model-len"],
                "--kv-cache-dtype",
                self.model["kv-cache-dtype"],
                "--num-speculative-tokens",
                self.model.get("num-speculative-tokens", 0),
                "-v",
            ]
            if self.a.kernels:
                cmd.extend(["--kernels", self.a.kernels])
            if self.a.oracle:
                cmd.extend(["--ref", self.a.oracle])
        else:
            cmd = [self.runtime, "--config", self.path / (label + ".yaml")]
        return list(map(str, cmd))

    def engine_config(self, home, label):
        cfg = deepcopy(self.cfg)
        cfg["server"]["radiance-home"] = str(home)
        model = cfg["models"]["offline"]
        a = self.a
        if a.mode == "record":
            model.update({"kld-record": str(self.path / "reference"), "kld-corpus": str(a.corpus.resolve())})
            if a.kld_top:
                model["kld-top"] = a.kld_top
        elif a.mode == "score":
            model.update({"kld-ref": str(a.reference.resolve()), "kld-out": str(self.path / label / "metrics.json")})
        elif a.mode in {"bench", "profile"}:
            model.update(
                {
                    "diagnose": str(self.path / label / "diag"),
                    "diagnose-tokens": a.tokens,
                    "diagnose-runs": a.runs,
                    "diagnose-concurrency": a.concurrency,
                    "diagnose-prefill": a.prefill,
                }
            )
            if a.corpus:
                model["diagnose-corpus"] = str(a.corpus.resolve())
            if a.mode == "profile":
                model["profile-ops"] = True
        else:
            raise ValueError("an explicit offline mode is required")
        return yaml_config(cfg)

    def execute(self, session, arm, label):
        home = self.home if arm == "baseline" else self.path / "candidate-home"
        clean_environment(session.env, home)
        if not self.capture:
            (self.path / (label + ".yaml")).write_text(self.engine_config(home, label))
        if self.a.mode == "profile":
            session.env["RADIANCE_PROFILE_EVERY"] = "128"
        if self.capture:
            session.env["OMP_NUM_THREADS"] = str(self.a.threads)
        folder = session.run(label, self.argv(arm, label))
        log = (folder / "stderr.log").read_text(errors="replace")
        expected = home / "kernels" / f"{self.a.library}.so"
        verify_loader(log, self.a.library, expected, session.arch)
        if self.capture:
            output = (folder / "stdout.log").read_text()
            oracle = re.findall(r"^\s*oracle\s+([\w-]+) \(host domain\)$", output, re.MULTILINE)
            if len(oracle) != 1 or (self.a.oracle and oracle[0] != self.a.oracle):
                raise ValueError("could not confirm the requested host reference plugin")
            result = capture_result(output, self.path / "model.rkb")
            return dict(result, op=self.a.op, selection=self.choice, oracle=oracle[0])
        if self.a.mode == "record":
            ref = self.path / "reference"
            files, meta = reference_files(ref)
            write_origin(ref, files, self.teacher(session.pci))
            return {"verdict": "recorded", "reference": str(ref), **meta}
        if self.a.mode == "score":
            return scores(folder / "metrics.json", self.ref["positions"])
        report = load_object(folder / "diag/diagnose.json")
        thermal_check(report, session.pci)
        if self.a.mode == "profile":
            ranking = rank_profile(folder / "stderr.log", self.a.rank or 0, self.a.top)
            return {"verdict": "profiled", "trace": str(folder / "stderr.log"), **ranking}
        trial = diagnose(report, arm, self.a)
        if self.first is None:
            self.first = report
        else:
            diff = compare_outputs(self.first, report)
            trial.evidence["parity"] = diff
            if diff["fixed_mismatches"]:
                trial.failures.append(f"fixed diagnostic output changed at {diff['first_fixed_change']}")
        save(folder / "trial.json", trial.as_record())
        self.trials.append(trial)
        return trial

    def evaluate(self, session):
        answers = {}
        for i, arm in enumerate(self.order, 1):
            answers[arm] = self.execute(session, arm, f"{i:02d}-{arm}")
            if self.trials and (self.trials[-1].failures or self.trials[-1].gaps):
                break
        if model_record(self.weights) != self.identity:
            raise ValueError("model file changed during testing")
        if self.a.mode == "score":
            result = {"verdict": "scored", "reference": self.ref, "reference_vs_baseline": self.origin}
            result.update({arm: pair[0] for arm, pair in answers.items()})
            if self.compare:
                result.update(compare_rows(answers["baseline"][1], answers["candidate"][1]))
            return result
        if self.a.mode != "bench":
            return answers["baseline"]
        result = judge(self.trials, self.a.pairs, self.compare, self.a.margin_pct)
        if result["verdict"] == "checked":
            result.update(verdict="measured", reason="unprofiled baseline, no candidate comparison")
        result["stability"] = [t.evidence["stability"]["verdict"] for t in self.trials]
        result["parity"] = [t.evidence["parity"] for t in self.trials[1:]]
        if self.trials and all(t.evidence.get("arrivals") for t in self.trials):
            result["arrival_scheduling"] = breakdown(
                (row for t in self.trials for row in t.evidence["arrivals"]),
                self.model.get("max-num-batched-tokens"),
            )
        if result["verdict"] in {"within_margin", "improved", "inconclusive"}:
            reasons = []
            if any(s != "stable" for s in result["stability"]):
                reasons.append("engine reported unstable or unjudged timing")
            if any(d["background_length_changes"] or d["background_prefix_mismatches"] for d in result["parity"]):
                reasons.append("outputs varied in background streams cancelled during the arrival test")
            if reasons:
                result.update(verdict="inconclusive", reason=", ".join(reasons))
        result["warnings"] = list(dict.fromkeys(w for t in self.trials for w in t.evidence["warnings"]))[:6]
        return result
