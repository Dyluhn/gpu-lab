"""Summarize native evidence without promoting a missing measurement to a pass."""

from __future__ import annotations

import html
import math
import re
import shutil
from pathlib import Path

from gpu_lab.feedback.session import load_object
from gpu_lab.workflow.plan import LIMITS, REQUIRED, number, text

VERDICTS = {0: "pass", 1: "fail", 2: "error", 3: "incomplete", 130: "interrupted"}


def describe(tool: str, data: dict) -> tuple[dict, str]:
    if tool == "perf":
        targets = [r for r in data["rows"] if r["target"]]
        metrics = {
            "performance": data["verdict"], "goal": data["plan"]["goal"],
            "targets": len(data["plan"]["targets"]), "achieved": sum(r["status"] == "gain" for r in targets),
            "workloads": len(data["plan"]["workloads"]), "checked": len(data["checks"]),
            "protected": sum(r["status"] == "protected" for r in data["rows"]),
            "proof": data["proof"]["status"],
        }
        return metrics, f"{data['verdict']} — {data['reason']}"
    if tool == "engine":
        from gpu_lab.engines.runner import describe as engine_description

        device = data.get("device", {})
        return {"protocol": data["protocol"], **device, **data["metrics"]}, engine_description(data)
    if tool == "compile":
        if data["verdict"] != "compiled" or data["runtime_tested"] or not data["results"]:
            raise ValueError("missing offline compiler results")
        count = len(data["results"])
        warnings = sum(bool(row["notices"]) for row in data["results"])
        return {"backend": data["backend"], "targets": len(data["targets"]), "objects": count,
                "objects_with_notices": warnings}, (
            f"{count} {data['backend']} objects checked offline, {warnings} with notices"
        )
    if tool == "verify":
        return {k: data[k] for k in ("backend", "arch", "level")}, (
            f"{data['backend']} {data['arch']} verified ({data['level']})"
        )
    if tool == "sol":
        floor = data["floors"]
        components = ("memory_ms", "compute_ms", "host_ms", "link_ms", "dispatch_ms")
        metrics = {k: floor[k] for k in ("floor_ms", "bound", *components) if floor.get(k) is not None}
        metrics.update(
            {k: data["workload"][k] for k in ("phase", "batch", "context", "tp", "compute_dtype", "chunk")}
        )
        detail = f"{floor['floor_ms']:.4g} ms floor, {floor['bound']}-bound"
        if floor["floor_over_measured"] is not None:
            metrics["floor_over_measured"] = floor["floor_over_measured"]
            detail += f", {floor['floor_over_measured']:.1%} of measured time"
        return metrics, detail
    if tool == "trace":
        ranks = list(data["ranks"].values()) if "ranks" in data else [data["results"]]
        if not ranks or any(not r.get("records") for r in ranks):
            raise ValueError("expected kernel events on every rank")
        busy = min(r["busy_pct"] for r in ranks)
        metrics = {"busy_pct": busy, "ranks": len(ranks), "records": sum(r["records"] for r in ranks)}
        detail = f"{busy:.1f}% busy" if len(ranks) == 1 else f"{busy:.1f}% minimum busy over {len(ranks)} ranks"
        if "per_step_ms" in ranks[0]:
            step_ms = max(r["per_step_ms"]["step"] for r in ranks)
            metrics["step_ms"] = step_ms
            detail += f", {step_ms:.4g} ms/step" + (" (slowest rank)" if len(ranks) > 1 else "")
        return metrics, detail
    if tool == "kld":
        metrics = {key: data[key] for key in ("kld_mean", "kld_p99", "top1_agreement", "positions", "method")}
        method = "top-K estimate" if data["method"] == "topk_approx" else "full vocabulary"
        return metrics, (
            f"mean KL {data['kld_mean']:.4g}, top-1 {data['top1_agreement']:.1%} "
            f"({method}, {data['positions']} positions)"
        )
    if tool == "contract":
        counts = data["counts"]
        detail = ", ".join(f"{n} {status}" for status, n in counts.items())
        # Summarize which rule needs attention without copying prompts or requests.
        for status in ("fail", "untested", "skip"):
            if cell := next((c for c in data["cells"] if c["status"] == status), None):
                detail += f". First {status} at {cell['check']} / {cell['point']} / {cell['rule']}"
                break
        return counts, detail
    if tool == "lds":
        metrics = {"kernel_count": data["kernel_count"]}
        if data["kernels"]:
            metrics["peak_lds_bytes"] = max(k["total_lds_bytes"] for k in data["kernels"])
            metrics["max_allowed_lds"] = data["max_allowed_lds"]
        failed = sum(not k["passed"] for k in data["kernels"])
        detail = f"{data['kernel_count']} kernels" + (f", {failed} failed" if failed else "")
        return metrics, data.get("error") or detail
    if tool == "tune":
        stats = data["statistics"]
        return stats, f"{stats['valid_configurations']} of {stats['total_configurations']} configurations valid"
    # Probe, calibration and worker comparisons use the guarded feedback protocol.
    if tool == "calibrate":
        metrics = {
            k: data[k] for k in ("stream_gbps", "host_to_device_gbps", "dispatch_us", "link_gbps") if k in data
        }
        return metrics, f"{data['stream_gbps']:.2f} GB/s memory bandwidth"
    if tool == "probe":
        return {"visible": data["visible"]}, f"{data['visible']} device(s) verified"
    return data.get("counts", {}), f"{data['verdict']} — {data.get('reason', '')}".rstrip(" —")


def check_limits(metrics, limits):
    checks = []
    for name, limit in limits.items():
        direction, key = name.split("_", 1)
        value = metrics.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"no finite measurement for {name}")
        passed = value <= limit if direction == "max" else value >= limit
        checks.append({"name": name, "limit": limit, "value": value, "passed": passed})
    return checks


def summarize(step, out: Path, code: int) -> dict:
    folder = out / step.folder
    stdout = folder / "stdout.log"
    if step.tool in {"contract", "calibrate", "feedback", "probe", "verify", "compile"}:
        evidence = folder / "results/result.json"
    elif step.tool == "tune":
        evidence = folder / "result.json"
    else:
        evidence = stdout
    if code not in VERDICTS:
        raise ValueError(f"tool exited with unexpected status {code}")
    if code in (2, 130):
        reason = "interrupted" if code == 130 else "tool failed"
        if step.tool == "lds" and stdout.stat().st_size:
            reason = load_object(stdout).get("error") or reason
        elif stdout.stat().st_size and step.tool in {"feedback", "calibrate", "probe", "engine", "verify", "compile", "perf"}:
            reason = load_object(stdout).get("reason", reason)
        elif err := (folder / "stderr.log").read_text(errors="replace").strip():
            reason = err.splitlines()[-1][:500]
        return {"verdict": VERDICTS[code], "detail": reason, "exit_code": code}
    if not evidence.is_file() or not evidence.stat().st_size:
        raise ValueError(f"{step.tool} returned {code} without a result. Check {step.folder}/stderr.log")
    data = load_object(evidence)
    if evidence == stdout:
        # A normal filename for downstream scripts regardless of native stdout mode.
        evidence = folder / "result.json"
        shutil.copyfile(stdout, evidence)
    if step.tool == "perf":
        # Copy this attempt, so archived reports never point at a later winner.
        src = Path(data["directory"])
        for name in ("report.html", "measurements.json", "Performance.lean"):
            if name != "Performance.lean" or data["proof"]["status"] == "proved":
                shutil.copyfile(src / name, folder / name)
    metrics, detail = describe(step.tool, data)
    if not isinstance(metrics, dict) or any(not (number(v) or text(v)) for v in metrics.values()):
        raise ValueError("expected finite numbers or labels in step metrics")
    limits = dict(step.limits)
    unavailable = []
    if step.tool == "engine":
        unavailable = [key for key in limits if key.split("_", 1)[1] not in metrics]
        for key in unavailable:
            limits.pop(key)
    checks = check_limits(metrics, limits) if code == 0 else []
    failed = [f"{c['name']} {c['limit']:g} (observed {c['value']:.6g})" for c in checks if not c["passed"]]
    if failed:
        code = 1
        detail += ". Outside limits: " + ", ".join(failed)
    if unavailable:
        code = code or 3
        detail += ". Missing measurements for " + ", ".join(unavailable)
    if metrics.get("floor_over_measured", 0) > 1:
        code = 1
        detail += ". Floor exceeds measurement. Check calibration, bits and workload."
    if code == 0 and step.tool == "lds" and not metrics["kernel_count"]:
        code, detail = 3, "No kernels to check"
    if code == 0 and step.tool == "tune" and not metrics["valid_configurations"]:
        code, detail = 3, "No configurations satisfied the constraints"
    return {
        "verdict": VERDICTS[code],
        "exit_code": code,
        "metrics": metrics,
        "checks": checks,
        "detail": detail,
        "result": str(evidence.relative_to(out)),
    }


def read_report(path: Path) -> dict:
    """Read a saved summary, never a command or an executable from the run."""
    data = load_object(path / "run.json" if path.is_dir() else path)
    if type(data.get("schema")) is not int or data["schema"] != 1 or data.get("kind") != "gpu-lab-run":
        raise ValueError("expected a GPU Lab workflow run.json with schema 1")
    code = data.get("exit_code")
    if type(code) is not int or code not in VERDICTS or VERDICTS[code] != data.get("verdict"):
        raise ValueError("unfinished workflow or inconsistent exit code")
    rows = data.get("steps")
    if (
        not isinstance(rows, list)
        or not rows
        or not all(text(data.get(k)) for k in ("name", "version", "started"))
        or type(data.get("synthetic")) is not bool
        or not number(data.get("elapsed_s"))
        or not re.fullmatch("[0-9a-f]{64}", data.get("workflow_sha256", ""))
    ):
        raise ValueError("invalid workflow report")
    seen = set()
    outcome = 0
    for row in rows:
        if not isinstance(row, dict) or not all(text(row.get(k)) for k in ("name", "tool", "verdict")):
            raise ValueError("invalid workflow step record")
        name, tool = row["name"], row["tool"]
        if tool not in REQUIRED or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name) or name in seen:
            raise ValueError("unknown tool or invalid step name")
        seen.add(name)
        if outcome:
            if row != {"name": name, "tool": tool, "verdict": "not_run"}:
                raise ValueError("expected remaining steps to be marked not_run")
            continue
        outcome = row.get("exit_code")
        if (
            type(outcome) is not int
            or VERDICTS.get(outcome) != row["verdict"]
            or not isinstance(row.get("detail"), str)
        ):
            raise ValueError(f"{name}: invalid step verdict")
        allowed = {f"steps/{name}/result.json", f"steps/{name}/results/result.json"}
        if ("result" in row or outcome == 0) and row.get("result") not in allowed:
            raise ValueError(f"{name}: invalid result path")
        metrics = row.get("metrics", {})
        if (
            not isinstance(metrics, dict)
            or any(not (number(v) or text(v)) for v in metrics.values())
            or not isinstance(row.get("checks", []), list)
        ):
            raise ValueError(f"{name}: invalid metrics")
        if outcome == 0 and not metrics and tool != "feedback":
            raise ValueError(f"{name}: invalid metrics")
        for check in row.get("checks", []):
            if (
                not isinstance(check, dict)
                or check.get("name") not in LIMITS.get(tool, set())
                or not number(check.get("limit"))
                or check_limits(metrics, {check["name"]: check["limit"]}) != [check]
                or type(check["passed"]) is not bool
                or not check["passed"]
                and outcome != 1
            ):
                raise ValueError(f"{name}: invalid or inconsistent limits")
    if code != outcome:
        raise ValueError("workflow verdict does not match completed steps")
    return data


def plain(data) -> str:
    lines = [f"{data['name']}   {data['verdict'].upper()}"]
    if data.get("synthetic"):
        lines.append("Synthetic example. These numbers do not describe this machine.")
    width = max(len(row["name"]) for row in data["steps"])
    lines.append("")
    for row in data["steps"]:
        lines.append(f"  {row['name']:<{width}}  {row['verdict']:<12} {row.get('detail', '')}".rstrip())
    return "\n".join(lines)


def _cell(value: str) -> str:
    escaped = html.escape(" ".join(value.splitlines()))
    # Do not let an error message or project name create an external Markdown image or link.
    return re.sub(r"[|\x60\[\]\\*_]", lambda m: f"&#{ord(m[0])};", escaped)


def markdown(data) -> str:
    version, started = _cell(data["version"]), _cell(data["started"])
    summary = f"**{data['verdict'].upper()}** · GPU Lab {version} · {started}"
    lines = [f"# {_cell(data['name'])}", "", summary, ""]
    if data.get("synthetic"):
        lines.extend(["> Synthetic example. These numbers do not describe this machine.", ""])
    lines.extend(["| Step | Tool | Verdict | Findings |", "|---|---|---|---|"])
    for row in data["steps"]:
        name = _cell(row["name"])
        if "result" in row:
            name = f"[{name}]({row['result']})"
        lines.append(
            f"| {name} | {_cell(row['tool'])} | {_cell(row['verdict'])} | {_cell(row.get('detail', ''))} |"
        )
    checks = [(s["name"], c) for s in data["steps"] for c in s.get("checks", [])]
    if checks:
        lines.extend(
            ["", "## Limits", "", "| Step | Rule | Limit | Observed | Verdict |", "|---|---|---:|---:|---|"]
        )
        for name, c in checks:
            lines.append(
                f"| {_cell(name)} | `{c['name']}` | {c['limit']:g} | {c['value']:.6g} | "
                f"{'pass' if c['passed'] else 'fail'} |"
            )
    lines.extend(["", f"Workflow SHA-256 `{data['workflow_sha256']}`", ""])
    return "\n".join(lines)
