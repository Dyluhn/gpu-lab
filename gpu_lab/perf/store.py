"""Serialize writers. Keep a separate immutable attempt for every check and screen."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from gpu_lab.feedback.session import digest as hash_file
from gpu_lab.feedback.session import load_object
from gpu_lab.perf.judge import decision, exact
from gpu_lab.perf.suite import digest, metrics, require


def atomic(path, text):
    """Publish a fully written file without opening anything through an old destination."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as tmp:
        scratch = Path(tmp.name)
        try:
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(scratch, path)
        finally:
            scratch.unlink(missing_ok=True)


def dump(path, data):
    atomic(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


@contextmanager
def locked(root):
    require(not root.is_symlink(), "use a real directory for performance history")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("performance store is busy. Finish the active comparison first.") from exc
        yield
    finally:
        os.close(fd)


def new_attempt(root):
    attempts = root / "attempts"
    require(not attempts.is_symlink(), "invalid attempts directory")
    attempts.mkdir(exist_ok=True, mode=0o700)
    now = datetime.now(UTC)
    path = attempts / (now.strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:12])
    path.mkdir(mode=0o700)
    return path, now.isoformat(timespec="seconds")


def state_of(suite, root):
    require(
        not root.is_symlink() and (not root.exists() or root.is_dir()), "invalid performance history directory"
    )
    path = root / "state.json"
    require(not path.is_symlink(), "invalid performance history path")
    if not path.exists():
        require(not (root / "report.html").exists(), "report exists without performance history")
        return {"schema": 1, "suite_sha256": suite.sha, "history": [], "anchors": {}}
    state = load_object(path)
    checksum = state.pop("checksum", None)
    require(state.get("schema") == 1 and checksum == digest(state), "damaged performance history")
    require(
        state["suite_sha256"] == suite.sha,
        "performance contract changed. Use the original inputs or start a new --store.",
    )
    history, anchors = state["history"], state["anchors"]
    require(isinstance(history, list) and isinstance(anchors, dict), "invalid performance history")
    for event in history:
        require(re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[0-9a-f]{12}", event["attempt"]), "invalid attempt ID")
    if anchors or history:
        require(
            anchors.keys() == {f"{n}.{m}" for n, w in suite.workloads.items() for m in metrics(w)},
            "history is missing anchors",
        )
        for values in anchors.values():
            require(all(exact(values[k]) > 0 for k in ("baseline", "best", "absolute")), "bad anchor")
    if history:
        latest = history[-1]
        attempt = root / "attempts" / latest["attempt"]
        require(
            hash_file(attempt / "result.json") == latest["result_sha256"], "latest accepted evidence changed"
        )
        record = load_object(attempt / "result.json")
        require(
            record["measurements_sha256"] == hash_file(attempt / "measurements.json"),
            "latest accepted measurements changed",
        )
        if record["proof"]["status"] == "proved":
            require(
                hash_file(attempt / "Performance.lean") == record["proof"]["sha256"],
                "latest certificate changed",
            )
    return state


def commit(root, state, report=None):
    if report is not None:
        state["report_sha256"] = hashlib.sha256(report.encode()).hexdigest()
    dump(root / "state.json", {**state, "checksum": digest(state)})
    if report is not None:
        atomic(root / "report.html", report)


def promote(state, record, folder):
    rows = record["rows"]
    require(
        record["mode"] == "check" and record["verdict"] == "improved" and record["exit_code"] == 0,
        "only a qualifying full run can be recorded",
    )
    verdict, *_ = decision(record["plan"], rows, record["checks"], screen=False)
    require(verdict == "improved", "a blocked comparison cannot change history")
    require(
        not record["plan"]["require_lean"] or record["proof"]["status"] == "proved",
        "a required proof is missing",
    )
    state["anchors"] = {
        r["key"]: {"best": r["next_best"], "absolute": r["next_absolute"], "baseline": r["initial_baseline"]}
        for r in rows
    }
    state["history"].append(
        {
            "attempt": record["attempt"],
            "started": record["started"],
            "candidate": record["candidate"],
            "goal": record["plan"]["goal"],
            "result_sha256": hash_file(folder / "result.json"),
            "worst_target_pct": min(r["worst_pct"] for r in rows if r["target"]),
            "proof": record["proof"]["status"],
        }
    )


def current(root, state, *, repair=False):
    if not state["history"]:
        return None
    latest = state["history"][-1]
    data = load_object(root / "attempts" / latest["attempt"] / "result.json")
    if repair:
        path = root / "report.html"
        if not path.is_file() or hash_file(path) != state["report_sha256"]:
            from gpu_lab.perf.report import render

            text = render(data, state["history"])
            atomic(path, text)
    return data
