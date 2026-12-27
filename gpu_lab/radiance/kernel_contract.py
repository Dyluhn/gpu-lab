#!/usr/bin/env python3
"""Offline rad-kbench parsing and the serving contract's kernel gate."""
import argparse
from collections import defaultdict
from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from statistics import median
from pathlib import Path
import re
import subprocess
import sys

import yaml

# The container harness also executes this file directly.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gpu_lab.radiance import op_floors
from gpu_lab.sol.ceilings import CeilingError, load_ceilings
from gpu_lab.contract.engine.verdict import FLOOR_ABOVE


@dataclass(frozen=True)
class Case:
    op: str
    point_key: str
    point_value: int
    domain: str | None
    kernel: str | None
    verdict: str
    note: str
    errors: str = ""


@dataclass(frozen=True)
class Gap:
    op: str
    reason: str
    count: int


@dataclass(frozen=True)
class Summary:
    checked: int
    passed: int
    failed: int
    skipped: int
    diverged: int
    capped: int


@dataclass
class Run:
    cases: list[Case] = field(default_factory=list)
    skipped: list[Gap] = field(default_factory=list)
    divergences: list[Gap] = field(default_factory=list)
    summary: Summary | None = None
    memory_guarded: int | None = None
    memory_overruns: int | None = None
    fusion_identical: int | None = None
    fusion_differences: int | None = None
    max_tok: int | None = None
    speed: op_floors.Speed | None = None


@dataclass(frozen=True)
class Contract:
    name: str
    sha256: str
    m_points: list[int]
    spec_concurrency: list[int]
    min_efficiency: float
    bench_flush_mib: int


SUMMARY = re.compile(
    r"^(\d+) checked, (\d+) passed, (\d+) failed, (\d+) skipped, "
    r"(\d+) diverged, (\d+) capped(?:\. worst rel_l2 = \S+)?$", re.M)
CASE = re.compile(
    r"(?P<op>\w+)\s+(?P<geometry>(?:\w+=\S+(?:\s+\d+)*\s+)+)"
    r"(?:(?P<domain>device|host)\s+(?P<kernel>\S+)\s+"
    r"(?P<errors>rel_l2=\S+\s+max_abs=\S+\s+max_rel=\S+\s+tol=\S+)\s+"
    r"(?P<verdict>ok|FAIL(?:\s+.*?)?)(?:\s+\[(?P<note>.+)\])?"
    r"|oracle refused:\s*(?P<refusal>.+)"
    # The kernel the engine selected refused the case's operands (rad-kbench describes them differently from how
    # the engine issues them): a failed device case, never a refusal that could read as "not served".
    r"|FAIL\s+(?P<rlib>\w+)/(?P<rkernel>\S+) refused the geometry it was selected for: (?P<rwhy>.+))")
HOST_LIBRARIES = {"libavx", "libref"}
MEMORY = re.compile(r"memory: (\d+) case\(s\) ran inside guarded allocations, (\d+) wrote outside one")
FUSIONS = re.compile(r"fusions: (\d+) byte-identical to their declared chain, (\d+) differ")
GAP = re.compile(r"(\w+)\s+\((.*)\)\s+x(\d+)")


def parse_case(line: str) -> Case:
    match = CASE.fullmatch(line)
    if not match:
        raise ValueError("unknown or malformed case")
    data = match.groupdict()
    geometry = dict(re.findall(r"(\w+)=(\S+)", data["geometry"]))
    keys = [key for key in ("M", "q_len") if key in geometry]
    if not keys:   # an op with no batch size (prefetch: bytes, nb) is one point; no contract size applies to it
        geometry, keys = {**geometry, "case": "0"}, ["case"]
    if len(keys) != 1 or not geometry[keys[0]].isdigit() or (keys[0] != "case" and int(geometry[keys[0]]) < 1):
        raise ValueError("case needs one positive M or q_len")
    for token in (data["errors"] or "").split():
        float(token.split("=", 1)[1])
    if data["rkernel"]:
        domain = "host" if data["rlib"] in HOST_LIBRARIES else "device"
        return Case(data["op"], keys[0], int(geometry[keys[0]]), domain, data["rkernel"],
                    "FAIL refused the geometry it was selected for", data["rwhy"])
    return Case(data["op"], keys[0], int(geometry[keys[0]]), data["domain"],
                data["kernel"], data["verdict"] or "refused",
                data["refusal"] or data["note"] or "", data["errors"] or "")


def metadata(line: str, started: bool, finished: bool) -> bool:
    if re.match(r"^[DIWEFT]\s+", line):
        return True
    if not started and re.match(r"^(rad-kbench |oracle\s+|libraries\s+|ops declared )", line):
        return True
    # --bench -v prints a progress line per timed case (tools/kbench_timer.cpp); its numbers are read from the report's
    # Speed table, not from here.
    if started and re.fullmatch(r"timed\s+\w+\s+\S+\s.*\s-?\d+(?:\.\d+)? us\s+n=\d+ ci=-?\d+(?:\.\d+)?%.*", line):
        return True
    # A failed case's detail lines (tools/rad_kbench.cpp, after the case line, which carries the FAIL itself).
    if started and re.fullmatch(r"per operand:(?:\s+\S+=[^\s(]+(?:\((?:[^()]|\([^()]*\))*\))?)+", line):
        return True
    if started and re.fullmatch(r"\d+ element\(s\) are finite on one side and not the other "
                                r"\(a failure at any tolerance\)|\d+ id\(s\) differ from the reference's"
                                r"(?: \(\d+ more are ties\))?", line):
        return True
    return finished and bool(re.match(
        r"^(\d+ of \d+ declared kernel row\(s\) ran;|every resolved kernel agrees with libref "
        r"|report written to |time: )", line))


def parse(text: str) -> Run:
    run, block, timing = Run(), None, False
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            block, timing = None, False
            continue
        try:
            if line == "skipped" or line == "described differently by the two libraries (not a correctness result)":
                block = run.skipped if line == "skipped" else run.divergences
            elif re.fullmatch(r"timing: \d+ case\(s\) timed"
                              r"(?:, \d+ of the \d+ on the device behind a gate)?"
                              r"(?:, \d+ not \(the report's speed notes say why\))?", line):
                timing = True
            elif timing and re.match(r"^(device: |cold: |launch floor: |read bandwidth \(|clock: )", line):
                continue
            elif match := SUMMARY.fullmatch(line):
                if run.summary is not None:
                    raise ValueError("duplicate summary")
                run.summary, block, timing = Summary(*map(int, match.groups())), None, False
            elif match := MEMORY.fullmatch(line):
                run.memory_guarded, run.memory_overruns = map(int, match.groups())
            elif match := FUSIONS.fullmatch(line):
                run.fusion_identical, run.fusion_differences = map(int, match.groups())
            elif block is not None and (match := GAP.fullmatch(line)):
                block.append(Gap(match[1], match[2], int(match[3])))
            elif metadata(line, bool(run.cases), run.summary is not None):
                continue
            else:
                run.cases.append(parse_case(line))
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}: {line}") from exc
    if run.summary is None:
        raise ValueError("missing rad-kbench summary line")
    return run


def cell(check, point, status, value, bar, reason=""):
    return dict(check=check, point=point, status=status, value=value, bar=bar, reason=reason)


def grouped(cases):
    groups = defaultdict(list)
    for case in cases:
        groups[(case.op, case.point_key, case.point_value)].append(case)
    return groups


def point(op, key, value):
    return {"op": op, key: value}


def aggregate(runs, check, field_name, measured_name):
    values = [getattr(run, field_name) for run in runs]
    count = sum(value or 0 for value in values)
    measured = sum(getattr(run, measured_name) or 0 for run in runs)
    status = "fail" if count else "untested" if None in values or not measured else "pass"
    reason = (f"{count} wrote outside an allocation" if check == "memory" else
              f"{count} fusion(s) differ from their declared chain") if count else ""
    if status == "untested":
        reason = f"{check} evidence missing or no cases measured"
    return cell(check, {}, status, count if status != "untested" else None, 0, reason)


def failure_cells(runs, groups):
    cells = []
    for (op, key, value), cases in sorted(groups.items()):
        errors = sorted({f"{c.kernel}: {c.errors} {c.verdict}" for c in cases if c.verdict.startswith("FAIL")})
        if errors:
            cells.append(cell("failures", point(op, key, value), "fail", len(errors), 0, "; ".join(errors)))
    reported = sum(run.summary.failed for run in runs)
    if not cells:
        status = "fail" if reported else "pass" if sum(r.summary.checked for r in runs) else "untested"
        cells.append(cell("failures", {}, status, reported, 0,
                          "summary reports failures without case details" if reported else
                          "no cases checked" if status == "untested" else ""))
    return cells


def fallback_cells(runs):
    cases = [c for r in runs if any(c.domain == "device" for c in r.cases)
             for c in r.cases if c.domain is not None]
    # A device case "described differently" from libref prints no case line: its kernel ran, it was not compared.
    diverged = {g.op for r in runs for g in r.divergences}
    cells = []
    for (op, key, value), cases in sorted(grouped(cases).items()):
        passed = any(c.domain == "device" and c.verdict == "ok" for c in cases)
        status = "pass" if passed else "untested" if op in diverged else "fail"
        reason = "" if passed else (f"no device kernel for op {op} at {key}={value}: "
                                   "it would run on the CPU or the reference")
        if status == "untested":
            reason = f"op {op} at {key}={value}: its device kernel's output is described differently from libref's"
        elif not passed and any(c.domain == "device" for c in cases):
            reason = f"no passing device kernel for op {op} at {key}={value}"
        cells.append(cell("device_fallback", point(op, key, value), status, passed, True, reason))
    return cells or [cell("device_fallback", {}, "untested", None, True, "no run has device cases")]


def unverified_cells(runs):
    gaps = defaultdict(list)
    for run in runs:
        for gap in run.skipped + run.divergences:
            gaps[gap.op].append(gap)
    cells = [cell("unverified", {"op": op}, "untested", sum(g.count for g in entries), 0,
                  "; ".join(sorted({g.reason for g in entries}))) for op, entries in sorted(gaps.items())]
    if any(r.summary.skipped > sum(g.count for g in r.skipped) + sum(c.verdict == "refused" for c in r.cases) or
           r.summary.diverged > sum(g.count for g in r.divergences) for r in runs):
        cells.append(cell("unverified", {}, "untested", None, 0, "summary has gaps without op details"))
    return cells or [cell("unverified", {}, "pass", 0, 0)]


def coverage_cells(runs, groups, sizes, spec_depth, max_seqs):
    swept = defaultdict(set)
    for op, key, value in groups:
        swept[(op, key)].add(value)
    cells, not_served = [], []
    maxima = []
    for run in runs:
        reached = {}
        for case in run.cases:
            pair = (case.op, case.point_key)
            reached[pair] = max(reached.get(pair, 0), case.point_value)
        maxima.append((run.max_tok, reached))
    for (op, key), values in sorted(swept.items()):
        if len(values) < 2:
            continue
        for value in sorted(set(sizes)):
            entries = groups.get((op, key, value), [])
            cases = [c for c in entries if c.domain == "device"]
            status = ("fail" if any(c.verdict.startswith("FAIL") for c in cases) else
                      "pass" if any(c.verdict == "ok" for c in cases) else "untested")
            reason = "" if status == "pass" else (f"rad-kbench never ran op {op} at {key}={value} "
                                                   "in the device domain" if not cases else "device case failed")
            bound = max_seqs * (spec_depth + 1)
            sequence_bound = key == "M" and max(values) == bound and value > bound
            if status == "untested" and entries and all(c.verdict == "refused" for c in entries):
                not_served.append(dict(op=op, key=key, value=value, why="reference refused",
                                       evidence={"refusals": sorted({c.note for c in entries})}))
                continue
            if status == "untested" and sequence_bound:
                # A declaration at fewer sequences is not evidence of a serving limit.
                reason = (f"rad-kbench declares at {max_seqs} sequences, so this op's rows stop at "
                          f"{bound} = {max_seqs} x ({spec_depth} + 1); rerun with --max-seqs")
            elif status == "untested" and not entries:
                capped = [reached[(op, key)] for max_tok, reached in maxima
                          if max_tok == value and (op, key) in reached and reached[(op, key)] < value]
                if capped:
                    not_served.append(dict(op=op, key=key, value=value, why="band",
                                           evidence={"largest": max(capped), "max_tok": value}))
                    continue
            cells.append(cell("coverage", point(op, key, value), status, bool(cases), True, reason))
    if not cells and not not_served:
        cells = [cell("coverage", {}, "untested", None, True, "no batch-size sweep or no contract sizes")]
    return cells, not_served


# A ceiling is a median of a few runs (calibrate) whose own spread is not recorded, and rad-kbench prints a case's
# interval to 0.1%: a kernel within 1% above its card's ceiling is at the ceiling, not proof of a wrong floor.
CEILING_TOLERANCE_PCT = 1.0


def speed_cells(runs, sizes, min_efficiency, ceilings=None, ceiling_error="", card=None):
    if ceilings is not None and not ceiling_error:
        try:
            for name in ("stream_gbps", "matrix_tflops.iu8", "matrix_tflops.bf16"):
                ceilings.need(name)
        except CeilingError as exc:
            ceiling_error = str(exc)
    groups, missing = defaultdict(list), {}
    for run in runs:
        if run.speed is None:
            for case in run.cases:
                if case.domain == "device" and case.point_value in sizes:
                    key = (case.op, case.point_key, case.point_value, case.kernel)
                    missing[key] = case
            continue
        for row in run.speed.rows:
            if not row.host and row.point_value in sizes:
                # Geometry and allocation distinguish different cases at the same serving size.
                key = (row.op, row.kernel, tuple(sorted(row.geometry.items())), row.operands)
                groups[key].append(row)
    # Each run measures its own launch floor (2.19-2.23 us over one 27B gate's 15 runs); the least of them is still a
    # floor for every launch, where a run's own can sit above a kernel timed in another run.
    launch = min((run.speed.launch_floor_us for run in runs if run.speed is not None), default=None)
    cells, seen = [], set()
    for rows in groups.values():
        timed = [r for r in rows if r.device_us is not None]
        row = timed[0] if timed else rows[0]
        if timed:
            row = replace(row, device_us=median(r.device_us for r in timed),
                          ci_pct=median(r.ci_pct for r in timed),
                          launch_floor_us=median(r.launch_floor_us for r in timed),
                          notes="; ".join(sorted({r.notes for r in rows if r.notes})))
        seen.add((row.op, row.point_key, row.point_value, row.kernel))
        p = dict(point(row.op, row.point_key, row.point_value), kernel=row.kernel, operands=row.operands)
        floor_us, detail = op_floors.floor(replace(row, launch_floor_us=launch), ceilings)
        if not card and not ceiling_error:
            floor_us, detail = None, f"{row.op}: no --card: per-card calibration is required"
        if ceiling_error:
            floor_us, detail = None, f"{row.op}: {ceiling_error}"
        evidence = dict(device_us=row.device_us, ci_pct=row.ci_pct, floor_us=None, bound=None,
                        bytes=None, bytes_from=None, flops=None, ceilings={},
                        launch_floor_us=row.launch_floor_us, notes=row.notes, card=card)
        efficiency, status, reason = None, "untested", detail if floor_us is None else ""
        if floor_us is not None:
            evidence.update(detail)
            efficiency = floor_us / row.device_us
            partial, warm = detail["partial"], detail["warm"]
            if partial and warm:
                status, reason = "untested", f"{row.op}: {partial}, and {warm}"
            elif warm and (efficiency >= min_efficiency):
                status, reason = "untested", (f"{row.op}: efficiency {efficiency:.3f} against a floor that may be "
                                              f"too high ({warm}), so it is not judged fast")
            elif efficiency > 1 + max(row.ci_pct, CEILING_TOLERANCE_PCT) / 100:
                status, reason = "fail", FLOOR_ABOVE
            elif efficiency < min_efficiency and partial:
                status, reason = "untested", (f"{row.op}: efficiency {efficiency:.3f} is below {min_efficiency} "
                                              f"against a bytes-only floor ({detail['partial']}), so it is not "
                                              "judged slow")
            elif efficiency < min_efficiency:
                status, reason = "fail", f"efficiency {efficiency:.3f} is below {min_efficiency}"
            else:
                status = "pass"
        cells.append(dict(cell("speed", p, status, efficiency, min_efficiency, reason), evidence=evidence))
    for key, case in sorted(missing.items()):
        if key not in seen:
            p = dict(point(case.op, case.point_key, case.point_value), kernel=case.kernel, operands=None)
            evidence = dict(device_us=None, ci_pct=None, floor_us=None, bound=None, bytes=None,
                            bytes_from=None, flops=None, ceilings={}, launch_floor_us=None, notes="", card=card)
            cells.append(dict(cell("speed", p, "untested", None, min_efficiency,
                                   f"{case.op}: no --bench report"), evidence=evidence))
    return cells


def verdict(cells):
    statuses = {c["status"] for c in cells}
    return "fail" if "fail" in statuses else "incomplete" if statuses & {"skip", "untested"} else "pass"


def judge(runs: list[Run], sizes: list[int], spec_depth=0, max_seqs=8, tp=1,
          min_efficiency=0.6, ceilings=None, ceiling_error="", card=None):
    if not runs:
        raise ValueError("at least one run is required")
    groups = grouped(c for run in runs for c in run.cases)
    cells = failure_cells(runs, groups)
    cells += [aggregate(runs, "memory", "memory_overruns", "memory_guarded"),
              aggregate(runs, "fusions", "fusion_differences", "fusion_identical")]
    # Per-row invariance (row i of an M-row call equals that row alone) is judged end to end, by the engine layer's
    # invariance check at every contract batch size: rad-kbench has no mode that compares one row across M.
    coverage, not_served = coverage_cells(runs, groups, sizes, spec_depth, max_seqs)
    cells += fallback_cells(runs) + unverified_cells(runs) + coverage
    cells += speed_cells(runs, sizes, min_efficiency, ceilings, ceiling_error, card)
    return {"cells": cells, "not_served": not_served, "kbench": {"max_seqs": max_seqs, "tp": tp},
            "verdict": verdict(cells)}


def load_contract(path) -> Contract:
    raw = Path(path).read_bytes()
    data = yaml.safe_load(raw)
    if not isinstance(data, dict) or type(data.get("contract")) is not int or data["contract"] != 1:
        raise ValueError("contract must be 1")
    if not isinstance(data.get("name"), str) or not data["name"].strip():
        raise ValueError("contract name must be a nonempty string")
    kernel = data.get("kernel")
    if kernel is None:
        raise ValueError(f"contract {data['name']} has no kernel section: an engine-only tier, nothing to run here")
    if not isinstance(kernel, dict):
        raise ValueError("kernel must be a mapping")
    unknown = set(kernel) - {"m_points", "spec_concurrency", "min_efficiency", "bench_flush_mib"}
    if unknown:
        raise ValueError(f"unknown kernel key: {', '.join(sorted(map(str, unknown)))}")
    for key in ("m_points", "spec_concurrency"):
        values = kernel.get(key)
        if not isinstance(values, list) or any(type(n) is not int or n < 1 for n in values):
            raise ValueError(f"kernel.{key} must be a list of positive integers")
    bar = kernel.get("min_efficiency")
    if type(bar) not in (int, float) or not math.isfinite(bar) or not 0 < bar <= 1:
        raise ValueError("kernel.min_efficiency must be a number in (0, 1]")
    flush = kernel.get("bench_flush_mib")
    if type(flush) is not int or flush < 1:
        raise ValueError("kernel.bench_flush_mib must be a positive integer")
    return Contract(data["name"], hashlib.sha256(raw).hexdigest(), kernel["m_points"],
                    kernel["spec_concurrency"], bar, flush)


def contract_sizes(contract, depth):
    if depth < 0:
        raise ValueError("spec depth must be nonnegative")
    return sorted(set(contract.m_points + ([c * (depth + 1) for c in contract.spec_concurrency] if depth else [])))


def execute(argv, destination, timeout, records):
    print(f"kernel: running {destination.name}", file=sys.stderr, flush=True)
    destination.with_suffix(".md").unlink(missing_ok=True)
    with destination.open("w") as output:
        completed = subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT, timeout=timeout, check=False)
    records.append({"argv": argv, "exit": completed.returncode, "file": str(destination)})
    text = destination.read_text()
    if completed.returncode and not SUMMARY.search(text):
        raise ValueError(f"rad-kbench crashed (exit {completed.returncode}); see {destination}")
    run = parse(text)
    report = destination.with_suffix(".md")
    if report.exists():
        run.speed = op_floors.parse(report.read_text())
    return run


def run_command(args, sizes, records, bench_flush_mib=1024):
    prefix = args.prefix[1:] if args.prefix[:1] == ["--"] else args.prefix
    if not prefix:
        raise ValueError("run requires a rad-kbench command prefix after --")
    if not 0 < args.timeout < float("inf"):
        raise ValueError("timeout must be positive and finite")
    flags = [] if args.max_seqs is None else ["--max-seqs", str(args.max_seqs)]
    if args.tp > 1:
        flags += ["--tp", str(args.tp)]
    prefix = prefix + flags
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bench = ["--bench", "--bench-flush", str(bench_flush_mib)]
    base = prefix + ["-v", "--max-cases", "1", *bench, "--report", str(out / "base.md")]
    runs = [execute(base, out / "base.txt", args.timeout, records)]
    runs[0].max_tok = None
    missing = sorted({next(v for k, v in c["point"].items() if k != "op")
                      for c in judge(runs, sizes, args.spec_depth, args.max_seqs or 8, args.tp)["cells"]
                      if c["check"] == "coverage" and c["status"] == "untested" and "op" in c["point"]})
    for size in missing:
        # A preceding run may have supplied refusal evidence for another missing size.
        current = judge(runs, [size], args.spec_depth, args.max_seqs or 8, args.tp)
        if not any(c["check"] == "coverage" and c["status"] == "untested" and "op" in c["point"]
                   for c in current["cells"]):
            continue
        argv = prefix + ["-v", "--max-cases", "1", "--max-tok", str(size), *bench,
                         "--report", str(out / f"maxtok-{size}.md")]
        run = execute(argv, out / f"maxtok-{size}.txt", args.timeout, records)
        run.max_tok = size
        runs.append(run)
    return runs


def exit_code(result):
    return {"pass": 0, "fail": 1, "incomplete": 3}[result["verdict"]]


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "judge"):
        command = commands.add_parser(name)
        command.add_argument("--contract", required=True)
        command.add_argument("--machine", help="machine JSON with measured per-card calibration")
        command.add_argument("--card", help="PCI address of the benchmark card; required with --machine for speed")
        command.add_argument("--spec-depth", type=int, default=0)
        command.add_argument("--max-seqs", type=positive_int,
                             help="sequences declared (default: 8, stock rad-kbench 2.1.0's fixed value)")
        if name == "run":
            command.add_argument("--tp", type=positive_int, default=1,
                                 help="declare rank 0's tensor-parallel shard shapes (default: 1)")
            command.add_argument("--out", required=True)
            command.add_argument("--timeout", type=float, default=1800)
            command.add_argument("prefix", nargs=argparse.REMAINDER)
        else:
            command.add_argument("files", nargs="+")
    args = parser.parse_args(argv)
    try:
        contract = load_contract(args.contract)
        sizes, records = contract_sizes(contract, args.spec_depth), []
        if args.command == "run":
            runs = run_command(args, sizes, records, contract.bench_flush_mib)
        else:
            runs = []
            for path in args.files:
                run = parse(Path(path).read_text())
                report = Path(path).with_suffix(".md")
                if report.exists():
                    run.speed = op_floors.parse(report.read_text())
                match = re.fullmatch(r"maxtok-([1-9]\d*)\.txt", Path(path).name)
                run.max_tok = int(match[1]) if match else None
                runs.append(run)
            records = [{"argv": [], "exit": None, "file": path} for path in args.files]
        ceilings, ceiling_error = None, ""
        if not args.machine:
            ceiling_error = "no --machine: measured per-card calibration is required"
        elif not args.card:
            ceiling_error = "no --card: per-card calibration is required"
        else:
            try:
                ceilings = load_ceilings(args.machine, card=args.card)
            except CeilingError as exc:
                ceiling_error = str(exc)
        result = dict(layer="kernel", contract=contract.name, contract_sha256=contract.sha256,
                      **judge(runs, sizes, args.spec_depth, args.max_seqs or 8, getattr(args, "tp", 1),
                              contract.min_efficiency, ceilings, ceiling_error, args.card), runs=records)
        counts = {status: sum(c["status"] == status for c in result["cells"])
                  for status in ("pass", "fail", "untested")}
        speeds = {status: sum(c["check"] == "speed" and c["status"] == status for c in result["cells"])
                  for status in ("pass", "fail", "untested")}
        print(f"kernel: {result['verdict']}: {counts['pass']} pass, {counts['fail']} fail, "
              f"{counts['untested']} untested, {len(result['not_served'])} not served; "
              f"speed: {speeds['pass']} pass / {speeds['fail']} fail / {speeds['untested']} untested",
              file=sys.stderr)
        rendered = json.dumps(result, indent=2) + "\n"
        if args.command == "run":
            (Path(args.out) / "result.json").write_text(rendered)
        else:
            print(rendered, end="")
        return exit_code(result)
    except (OSError, ValueError, yaml.YAMLError, subprocess.TimeoutExpired) as exc:
        print(f"kernel: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
