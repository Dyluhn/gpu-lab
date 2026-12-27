"""One comparison loop for live clients, portable evidence and Python adapters."""

from __future__ import annotations

import subprocess
import time
from copy import deepcopy
from pathlib import Path

from gpu_lab import __version__
from gpu_lab.engines.profile import EngineError
from gpu_lab.feedback.judge import order
from gpu_lab.feedback.session import digest as hash_file
from gpu_lab.perf import store
from gpu_lab.perf.gaps import estimates, opportunities
from gpu_lab.perf.judge import assess_workload, decision, validate_trial
from gpu_lab.perf.paired import Paired, prepare_source
from gpu_lab.perf.suite import load, names, require


def selection(suite, goal, screen, only):
    if only is not None:
        require(screen, "--only is restricted to screening")
        names(only, suite.workloads, "--only")
        return list(only)
    first = suite.cfg["goals"][goal]
    return first + [k for k in suite.workloads if k not in first]


def attempt(suite, plan, source, selected, screen, lean, folder, record, emit, device):
    count = 1 if screen else plan["pairs"]
    raw = {}
    checks, rows = record["checks"], record["rows"]
    pin = record["anchors"]
    try:
        for name in selected:
            pairs = []
            for i, arm in enumerate(order(count, True)):
                pair = i // 2 + 1
                trial = source.collect(name, pair, arm, folder)
                if device is not None:
                    require(source.identity == device, "device identity differs from the recorded reference")
                validate_trial(suite, name, trial, pair, arm)
                if not i % 2:
                    pairs.append({})
                pairs[-1][arm] = trial
                raw[name] = pairs
                emit("trial", workload=name, pair=pair, arm=arm, metrics=trial["metrics"], error=trial["error"])
                if not i % 2 and trial["error"] > plan["workloads"][name]["max_error"]:
                    break
                if i % 2:
                    # Emit the first useful delta as soon as both arms complete.
                    quality, preview = assess_workload(plan, name, pairs[-1:], pin)
                    emit(
                        "pair",
                        workload=name,
                        pair=pair,
                        correct=quality["passed"],
                        diagnostic_only=True,
                        status={r["metric"]: r["status"] for r in preview},
                        gain_pct={r["metric"]: r["gain_pct"] for r in preview},
                    )
                    if not quality["passed"]:
                        break
            check, outcomes = assess_workload(plan, name, pairs, pin)
            checks.append(check)
            rows.extend(outcomes)
            emit("workload", workload=name, correctness=check, rows=outcomes)
            if not check["passed"]:
                break
        source.validate_again()
        require(load(suite.path).sha == suite.sha, "performance contract changed during the run")
        if source.identity:
            record["device"] = source.identity
        record["estimates"] = estimates(suite.models, rows)
        record["opportunities"] = opportunities(plan, record["estimates"])
        verdict, code, reason, hint, blocker = decision(plan, rows, checks, screen=screen)
        record["first_blocker"] = blocker
        if verdict == "improved" and lean:
            from gpu_lab.perf import proof

            record["proof"] = {"status": "unverified"}
            program = proof.program(plan, raw, pin, record["estimates"])
            details = proof.verify(program)
            store.atomic(folder / "Performance.lean", program)
            record["proof"] = details
            emit("proof", **details)
        return verdict, code, reason, hint
    finally:
        store.dump(folder / "measurements.json", raw)
        record["measurements_sha256"] = hash_file(folder / "measurements.json")
        checked = {c["workload"] for c in checks}
        record["untested"] = [k for k in suite.workloads if k not in checked]


def run(suite, source, *, root, goal, selected, screen=False, lean=False, emit=None):
    from gpu_lab.perf.report import render

    def send(event, **data):
        if emit is not None:
            # An observer must not be able to change a decision by mutating its payload.
            emit(event, **deepcopy(data))

    require(type(screen) is bool and type(lean) is bool, "screen and lean must be booleans")
    start = time.perf_counter()
    plan = suite.describe(goal)
    require(source.label != plan["baseline"], "candidate and baseline must have different build IDs")
    with store.locked(root):
        state = store.state_of(suite, root)
        folder, started = store.new_attempt(root)
        record = {
            "schema": 1,
            "kind": "performance-result",
            "version": __version__,
            "attempt": folder.name,
            "started": started,
            "mode": "screen" if screen else "check",
            "plan": plan,
            "candidate": source.label,
            "candidate_sha256": source.sha,
            "anchors": state["anchors"],
            "checks": [],
            "rows": [],
            "estimates": [],
            "opportunities": [],
            "proof": {"status": "not_run"},
            "previous": state["history"][-1]["attempt"] if state["history"] else None,
        }
        send(
            "start",
            mode=record["mode"],
            attempt=folder.name,
            suite_sha256=suite.sha,
            workloads=selected,
            synthetic=plan["synthetic"],
        )
        try:
            outcome = attempt(
                suite,
                plan,
                source,
                selected,
                screen,
                lean or plan["require_lean"],
                folder,
                record,
                send,
                state.get("device"),
            )
        except KeyboardInterrupt:
            outcome = "interrupted", 130, "Comparison interrupted.", "Start a fresh check."
        except (
            EngineError,
            ValueError,
            OSError,
            TypeError,
            KeyError,
            ArithmeticError,
            subprocess.SubprocessError,
        ) as e:
            outcome = "error", 2, str(e), "Correct the incomplete evidence before continuing."
        verdict, code, reason, hint = outcome
        record.update(
            verdict=verdict,
            exit_code=code,
            reason=reason,
            next_action=hint,
            elapsed_ms=round((time.perf_counter() - start) * 1000, 3),
        )
        store.dump(folder / "result.json", record)
        store.atomic(folder / "report.html", render(record))
        if not state["anchors"] and record.get("device"):
            state["device"] = record["device"]
        if verdict == "improved":
            store.promote(state, record, folder)
            store.commit(root, state, render(record, state["history"]))
        elif not screen and not state["anchors"] and code in (1, 3) and verdict != "incorrect":
            # Pin the first valid reference even when the candidate did not qualify.
            state["anchors"] = {
                r["key"]: {"baseline": r["initial_baseline"], "best": "1", "absolute": r["initial_baseline"]}
                for r in record["rows"]
            }
            store.commit(root, state)
        return {
            **record,
            "directory": str(folder),
            "promoted": verdict == "improved",
            "report": str(root / "report.html") if state["history"] else None,
        }


def compare(
    project, candidate, *, goal=None, only=None, screen=False, lean=False, root=None, build=None, emit=None
):
    """Evaluate a candidate path or paired evidence dictionary. No execution of imported trial data."""
    suite = load(Path(project))
    goal = suite.target(goal)
    selected = selection(suite, goal, screen, only)
    if isinstance(candidate, dict):
        require(not suite.live and build is None, "measurement dictionaries require a paired suite")
        source = Paired(suite, deepcopy(candidate), selected=selected, screen=screen)
    else:
        source = prepare_source(suite, Path(candidate).resolve(strict=True), selected, screen, build, goal=goal)
    directory = Path(root).absolute() if root is not None else suite.root / "runs/performance"
    return run(suite, source, root=directory, goal=goal, selected=selected, screen=screen, lean=lean, emit=emit)


class _Callbacks:
    identity = None

    def __init__(self, suite, baseline, candidate, build):
        from gpu_lab.perf.suite import digest, label

        require(not suite.live, "in-process measurements need a paired suite")
        require(callable(baseline) and callable(candidate), "provide two benchmark callbacks")
        self.label = label(build, "build")
        self.sha = digest({"build": build})
        self.suite = suite
        self.callbacks = {"baseline": baseline, "candidate": candidate}

    def collect(self, name, pair, arm, directory):
        from gpu_lab.perf.suite import fields, metrics

        w = self.suite.workloads[name]
        request = {
            "arm": arm,
            "workload": name,
            "pair": pair,
            "metrics": metrics(w),
            "conditions": deepcopy(w["conditions"]),
        }
        try:
            output = deepcopy(self.callbacks[arm](request))
        # Keep private inputs out of messages from third-party engines.
        except Exception:  # noqa: BLE001
            raise ValueError(f"{name} {arm} measurement callback failed") from None
        fields(output, {"metrics", "oracle", "conditions", "error"}, name="callback result")
        return {"workload": name, "pair": pair, "arm": arm, **output}

    def validate_again(self):
        # The application owns the loaded models and identifies their builds.
        pass


def measure(
    project, baseline, candidate, *, build, goal=None, screen=False, only=None, lean=False, root=None, emit=None
):
    """Benchmark in-process functions on the calling thread. Each receives a request dictionary.

    Return metrics, observed conditions, oracle ID and measured error. The caller owns clocks,
    synchronization, memory, device placement and correctness checks. A screen never promotes.
    """
    suite = load(Path(project))
    goal = suite.target(goal)
    selected = selection(suite, goal, screen, only)
    source = _Callbacks(suite, baseline, candidate, build)
    directory = Path(root).absolute() if root is not None else suite.root / "runs/performance"

    return run(suite, source, root=directory, goal=goal, selected=selected, screen=screen, lean=lean, emit=emit)
