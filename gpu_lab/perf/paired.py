"""Portable input for an instrumented benchmark or in-process adapter."""

from __future__ import annotations

import hashlib

from gpu_lab.engines.profile import read_file, strict_json
from gpu_lab.perf.judge import pairs_for
from gpu_lab.perf.suite import digest, fields, integer, label, require


class Paired:
    identity = None

    def __init__(self, suite, data, *, selected, screen, sha=None):
        fields(data, {"schema", "suite_sha256", "candidate", "trials"}, name="paired evidence")
        integer(data["schema"], 1, 1, "paired schema")
        require(data["suite_sha256"] == suite.sha, "suite fingerprint changed. Collect fresh paired trials.")
        self.label = label(data["candidate"], "candidate")
        self.sha = sha or digest(data)
        require(isinstance(data["trials"], list), "expected paired trials")
        grouped = {k: [] for k in suite.workloads}
        for row in data["trials"]:
            require(
                isinstance(row, dict) and isinstance(row.get("workload"), str) and row["workload"] in grouped,
                "unknown or invalid workload in trials",
            )
            grouped[row["workload"]].append(row)
        self.pairs = {}
        for name in selected:
            rows = grouped[name]
            n = 1 if screen and len(rows) == 2 else suite.cfg["pairs"]
            self.pairs[name] = pairs_for(suite, name, rows, n)

    def collect(self, name, pair, arm, directory):
        return self.pairs[name][pair - 1][arm]

    def validate_again(self):
        # Paired measurements are frozen in memory at preflight.
        pass


def prepare_source(suite, candidate, selected, screen, build=None, *, goal=None):
    if suite.live:
        from gpu_lab.perf.live import Live

        live = Live(suite, candidate, label(build, "build") if build is not None else None)
        if not screen:
            live.require_distinct(suite.cfg["goals"][suite.target(goal)])
        return live
    require(build is None, "paired evidence already names its candidate")
    raw = read_file(candidate)
    return Paired(
        suite, strict_json(raw), selected=selected, screen=screen, sha=hashlib.sha256(raw).hexdigest()
    )
