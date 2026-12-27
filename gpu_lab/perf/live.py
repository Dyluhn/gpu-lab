"""Reuse the engine client. Keep private inputs and outputs out of performance evidence."""

from __future__ import annotations

import re
import tomllib
from types import SimpleNamespace

from gpu_lab.engines import guarded
from gpu_lab.engines.profile import LOCAL, read_file
from gpu_lab.engines.runner import DEFAULTS, prepare, run
from gpu_lab.feedback.session import digest as artifact_hash
from gpu_lab.feedback.session import save
from gpu_lab.hardware import BACKENDS
from gpu_lab.perf.suite import (
    digest,
    fields,
    integer,
    label,
    metrics,
    positive,
    require,
)


def fingerprint(job):
    p = job.profile
    files = {}
    if p.protocol == "python":
        files["script"] = artifact_hash(p.root / p.settings["script"])
    elif p.protocol in ("command", "stdio"):
        # Include local scripts and binaries without disclosing their arguments.
        for index, arg in enumerate(p.settings["command"]):
            path = p.root / arg
            if len(arg) <= 240 and path.is_file():
                files[str(index)] = artifact_hash(path)
    return {"profile": p.digest, "cases": job.digest, "files": files}


def prepare_arm(root, cfg, candidate=None):
    device = cfg.get("device")
    if device is not None:
        fields(device, {"backend", "pci"}, {"idle_mib"}, name="device")
        require(device["backend"] in BACKENDS, "unknown device backend")
        require(
            re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", str(device["pci"])),
            "set device.pci to a full lowercase PCI address",
        )
        integer(device.get("idle_mib", 512), 0, 10**7, "idle_mib")
    profiles = {}
    if candidate is not None:
        override = tomllib.loads(read_file(candidate).decode())
        if "profiles" in override:
            fields(override, {"profiles"}, name="candidate")
            fields(override["profiles"], cfg["workloads"], name="candidate profiles")
            profiles = {k: candidate.parent / label(v, k) for k, v in override["profiles"].items()}
    jobs, hashes = {}, {}
    for name, w in cfg["workloads"].items():
        path = root / w["profile"] if candidate is None else profiles.get(name, candidate)
        opts = {**DEFAULTS, **{k: w[k] for k in DEFAULTS if k in w}}
        for k in ("concurrency", "warmup", "repeat", "max_tokens"):
            integer(opts[k], 0 if k == "warmup" else 1, 10**8, k)
        positive(opts["timeout"], "timeout")
        job = prepare(path, root / w["cases"], **opts)
        require(
            all("expected" in c or "contains" in c for c in job.cases),
            f"{name} requires an assertion on every case",
        )
        if device:
            guarded.validate(job, device=device["pci"], backend=device["backend"])
        if candidate is None:
            w.update(conditions={"cases_sha256": job.digest, **opts}, oracle=job.digest, max_error=0)
        else:
            require(job.digest == w["oracle"], f"{name} cases changed during preflight")
        hashes[name] = fingerprint(job)
        jobs[name] = job
    return jobs, hashes


class Live:
    def __init__(self, suite, candidate, label_override=None):
        self.suite = suite
        self.candidate_path = candidate
        jobs, hashes = prepare_arm(suite.root, suite.cfg, candidate)
        self.jobs = {"baseline": suite.baseline, "candidate": jobs}
        self.hashes = hashes
        self.sha = digest(hashes)
        self.label = label_override or f"build-{self.sha[:12]}"
        self.identity = None
        self.tokens = {}

    def require_distinct(self, targets):
        for name in targets:
            baseline = self.jobs["baseline"][name].profile
            candidate = self.jobs["candidate"][name].profile
            same_root = baseline.protocol not in LOCAL or baseline.root.resolve() == candidate.root.resolve()
            require(
                not same_root or baseline.settings != candidate.settings,
                f"{name} uses the same engine profile on both arms. Use a screen for a control.",
            )

    def validate_again(self):
        # Reject a mid-run edit to a candidate script or profile.
        _, hashes = prepare_arm(self.suite.root, self.suite.cfg, self.candidate_path)
        require(self.hashes == hashes, "candidate changed during the run")

    def collect(self, name, pair, arm, directory):
        job = self.jobs[arm][name]
        w = self.suite.workloads[name]
        folder = directory / "engine" / name / f"{pair}-{arm}"
        folder.mkdir(mode=0o700, parents=True)
        if d := self.suite.cfg.get("device"):
            args = SimpleNamespace(
                device=d["pci"],
                expect_pci=d["pci"],
                backend=d["backend"],
                idle_mib=d.get("idle_mib"),
                lock=None,
                out=folder,
                **job.options,
            )
            result = guarded.run_guarded(job, args)
            self.identity = self.identity or result["device"]
            require(result["device"] == self.identity, f"{name} device identity changed")
        else:
            result = run(job)
        save(folder / "result.json", result)
        if result["exit_code"] == 130:
            raise KeyboardInterrupt
        require(result["exit_code"] in (0, 1), f"{name} {arm} engine error. Check its result.json")
        m = result["metrics"]
        require(
            m["requests"] == m["assertions"] == len(job.cases) * job.options["repeat"],
            f"{name} incomplete output checks",
        )
        require(
            m["peak_in_flight"] == job.options["concurrency"],
            f"{name} observed {m['peak_in_flight']} overlapping requests, expected {job.options['concurrency']}",
        )
        require(all(k in m for k in metrics(w)), f"{name} lacks a required engine metric")
        lengths = [row.get("output_tokens") for row in result["samples"]]
        require(self.tokens.setdefault(name, lengths) == lengths, f"{name} output token counts changed")
        return {
            "workload": name,
            "pair": pair,
            "arm": arm,
            "oracle": job.digest,
            "error": m["mismatches"],
            "conditions": w["conditions"],
            "metrics": {k: m[k] for k in metrics(w)},
        }
