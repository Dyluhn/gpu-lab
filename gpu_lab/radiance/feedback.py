"""Narrow, reference-checked rad-kbench fixture replay. No engine launch or weights required."""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from pathlib import Path

from gpu_lab.feedback.judge import Case, Trial
from gpu_lab.feedback.session import file_record
from gpu_lab.radiance import op_floors
from gpu_lab.sol.ceilings import load_ceilings

SUMMARY = re.compile(
    r"^(\d+) checked, (\d+) passed, (\d+) failed, (\d+) skipped, (\d+) diverged, (\d+) capped"
    r"(?:, (\d+) vacuous)?(?:, (\d+) stale)?(?:, (\d+) unserved)?\. worst rel_l2 = (\S+)$",
    re.MULTILINE,
)
MEMORY = re.compile(r"^memory: (\d+) case\(s\) ran inside guarded allocations, (\d+) wrote outside one$", re.MULTILINE)
CORRECTNESS = ["op", "kernel", "library", "domain", "geometry", "tuned", "n", "verdict", "rel_l2", "tol"]


def table(text: str, heading: str, columns: list[str]):
    if text.count(f"## {heading}\n") != 1:
        raise ValueError(f"missing or duplicate {heading} section")
    section = text.split(f"## {heading}\n")[1].split("\n## ", 1)[0]
    rows = [[v.strip() for v in line.split("|")[1:-1]] for line in section.splitlines() if line.startswith("|")]
    if (
        len(rows) < 2
        or rows[0] != columns
        or any(len(row) != len(columns) for row in rows)
        or any(not re.fullmatch(":?-+:?", v) for v in rows[1])
    ):
        raise ValueError(f"invalid {heading} table")
    return rows[2:]


def parse(text: str, log: str, code: int, arm: str, op: str, library: str | None, ref: str, ceilings=None):
    trial = Trial(arm, [])
    summaries, memory = SUMMARY.findall(log), MEMORY.findall(log)
    if len(summaries) != 1 or len(memory) != 1:
        raise ValueError("missing or ambiguous kbench summary or memory checks")
    numbers = [int(s or 0) for s in summaries[0][:-1]]
    checked, passed, failed, skipped, diverged, capped, vacuous, stale, unserved = numbers
    guarded, overrun = map(int, memory[0])
    trial.evidence.update(
        checked=checked,
        passed=passed,
        skipped=skipped,
        failed=failed,
        diverged=diverged,
        capped=capped,
        stale=stale,
        unserved=unserved,
        vacuous=vacuous,
        guarded=guarded,
        overruns=overrun,
    )
    if failed or diverged or overrun:
        trial.failures.append(f"{failed} failed, {diverged} diverged, {overrun} out-of-bounds writes")
        trial.failures.extend(line.strip()[:400] for line in log.splitlines() if "FAIL" in line)
        return trial
    if skipped or vacuous or stale or unserved or not guarded or passed != checked or not checked:
        causes = [
            line.strip().replace("--max-bytes", "--max-mib")[:300]
            for line in log.splitlines()
            if any(reason in line for reason in ("MiB budget", "no reference", "no kernel", "vacuous case"))
        ]
        if causes:
            trial.gaps.extend(dict.fromkeys(causes))
        elif not checked:
            trial.gaps.append(f"no checked cases for prefix {op}. Inspect the fixture's operation names")
        elif not guarded:
            trial.gaps.append(f"no guarded device checks for {op}")
        else:
            trial.gaps.append(f"reference coverage incomplete: {trial.evidence}")
        return trial
    if code:
        raise ValueError(f"rad-kbench exited {code} despite the summary")
    # The runner combines layer repeats in the report. Match timings to the checked
    # geometry AND selected library, never to the order of a timing table.
    observed, accounted, host_checks = {}, 0, 0
    for row in table(text, "Correctness", CORRECTNESS):
        name, kernel, lib, domain, geom, _, n, verdict, error, limit = row
        if verdict not in ("ok", "ok (synth w)"):
            if "FAIL" in verdict:
                trial.failures.append(f"{name} {geom}: {verdict}")
            else:
                trial.gaps.append(f"{name} {geom}: {verdict}")
            continue
        if domain not in {"device", "host"} or not n.isdigit() or int(n) <= 0:
            raise ValueError("invalid correctness domain or count")
        accounted += int(n)
        if domain == "host":
            host_checks += int(n)
            continue
        if any(not math.isfinite(float(v)) or float(v) < 0 for v in (error, limit)):
            raise ValueError("invalid reference error or tolerance")
        if float(error) > float(limit):
            trial.failures.append(f"{name} {geom}: reported error {error} exceeds tolerance {limit}")
        key = name.strip("`"), kernel.strip("`"), lib, geom.strip("`")
        if not key[0].startswith(op) or int(n) < 1 or key in observed:
            raise ValueError(f"unexpected or ambiguous correctness row {key}")
        observed[key] = (int(n), error, limit)
    if trial.failures or trial.gaps:
        return trial
    if accounted != checked:
        raise ValueError(f"correctness table accounts for {accounted} checks, summary says {checked}")
    # Only device buffers have red zones. The summary also counts CPU implementations.
    trial.evidence.update(host_checks=host_checks, device_checks=checked - host_checks)
    if guarded != checked - host_checks:
        trial.gaps.append(f"expected {checked - host_checks} guarded device checks, got {guarded}")
        return trial
    counts = Counter(k[2] for k in observed)
    trial.evidence["device_rows_by_library"] = dict(counts)
    wanted = {k for k in observed if not library or k[2] == library}
    if not wanted:
        trial.gaps.append(f"{library or 'device'} did not execute {op}. Observed libraries: {dict(counts)}")
        return trial
    if library and len(wanted) != len(observed):
        trial.gaps.append(f"some device cases used a different library than {library}: {dict(counts)}")
        return trial
    speed = op_floors.parse(text)
    timing_rows = table(text, "Speed", op_floors.HEADER)
    if len(timing_rows) != len(speed.rows):
        raise ValueError("inconsistent speed table")
    matched = set()
    for row, fields in zip(speed.rows, timing_rows, strict=True):
        if row.host or (library and row.library != library):
            continue
        geom = fields[3].strip("`")
        key = row.op, row.kernel, row.library, geom
        if key not in wanted or key in matched:
            raise ValueError(f"timing without a unique correctness row: {key}")
        matched.add(key)
        n, err, tol = observed[key]
        samples = int(fields[8]) if fields[8].isdigit() else 0
        case_id = f"{row.op} {geom} [{row.library}]"
        info = {
            "op": row.op,
            "geometry": row.geometry,
            "checks": n,
            "rel_l2": err,
            "tolerance": tol,
            "batches": samples,
            "notes": row.notes,
            "operands": row.operands,
            "launch_floor_us": row.launch_floor_us,
        }
        if ceilings:
            floor, evidence = op_floors.floor(row, ceilings)
            info["floor"] = evidence
            if floor and not evidence["partial"] and not evidence["warm"] and row.device_us:
                info["efficiency"] = floor / row.device_us
        spread = row.ci_pct if fields[9] != "-" and samples >= 6 else None
        if "order of magnitude" in row.notes or row.device_us is None:
            trial.gaps.append(f"{case_id}: unreliable device timing ({row.notes or 'missing'})")
        trial.cases.append(Case(case_id, row.device_us, f"{ref}:{tol}:{n}", spread, row.kernel, row.library, info))
    if missing := wanted - matched:
        trial.gaps.append(f"{len(missing)} checked device rows without matching timing: {min(missing)}")
    return trial


def filters(items):
    terms = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not re.fullmatch(r"\w+", key) or key in terms or not value:
            raise ValueError("--where needs distinct key=value terms")
        terms[key] = value
    return terms


def focus(trial, terms):
    """Restrict timing judgments only. Retain failures and incomplete reference checks everywhere."""
    if not terms or trial.failures or trial.gaps:
        return trial
    retained = []
    for case in trial.cases:
        fields = {**case.details["geometry"], "op": case.details["op"], "kernel": case.kernel}
        if all(fields.get(k) == v for k, v in terms.items()):
            retained.append(case)
    trial.evidence.update(where=terms, timed_before_filter=len(trial.cases), timed_after_filter=len(retained))
    trial.cases = retained
    if not retained:
        trial.gaps.append(f"no measured device row matches {terms}")
    return trial


def verify_loader(log, library, expected, arch):
    devices = re.findall(r"^I device: \w+ backend, (\d+) device\(s\) \[([^\]]+)\]$", log, re.MULTILINE)
    targets = arch.split(",")
    inventory = " ".join(f"{i}:{name}" for i, name in enumerate(targets))
    if devices != [(str(len(targets)), inventory)]:
        raise ValueError("Radiance did not confirm the selected device architectures in order")
    if not library:
        return
    loaded = re.findall(
        r"^D loader\.cpp:\d+\s+plugin \d+: " + re.escape(library) + r" \S+ \((.+)\) -- ", log, re.MULTILINE
    )
    if len(loaded) != 1 or Path(loaded[0]).resolve(strict=True) != expected.resolve(strict=True):
        raise ValueError(f"could not confirm loading {library} from {expected}")


def overlay(home: Path, candidate: Path, target: str, dest: Path):
    """Substitute only the requested kernel library. No changes to the active runtime."""
    dest.mkdir()
    kernels = dest / "kernels"
    kernels.mkdir()
    for p in home.iterdir():
        if p.name not in {"kernels", "cache"}:
            (dest / p.name).symlink_to(p)
    for p in (home / "kernels").iterdir():
        (kernels / p.name).symlink_to(candidate if p.name == target + ".so" else p)


class Replay:
    def __init__(self, args, out: Path):
        self.args = args
        self.home = args.home.resolve(strict=True)
        self.fixture = args.fixture.resolve(strict=True)
        self.kbench = args.kbench.resolve(strict=True)
        self.out = out
        self.library = args.library
        self.terms = filters(args.where)
        pending_build = bool(args.dry_run and args.edit)
        self.candidate = args.candidate.resolve(strict=not pending_build) if args.candidate else None
        if not os.access(self.kbench, os.X_OK):
            raise ValueError(f"{self.kbench} is not executable")
        if not re.fullmatch(r"[A-Za-z0-9_]+", args.op):
            raise ValueError("use one explicit operation prefix")
        if self.candidate and not self.library:
            raise ValueError("--candidate requires --library to prove the change ran")
        if self.library and (not re.fullmatch(r"[\w.-]+", self.library) or self.library == "libref"):
            raise ValueError("--library must name a device library, not the reference")
        kernels = self.home / "kernels"
        files = {"kbench": self.kbench, "fixture": self.fixture, "libref.so": kernels / "libref.so"}
        if self.library:
            files[self.library + ".so"] = kernels / (self.library + ".so")
            if (kernels / "libgeneric.so").exists():
                files["libgeneric.so"] = kernels / "libgeneric.so"
        else:
            files.update({p.name: p for p in kernels.glob("*.so")})
        if self.candidate and not pending_build:
            files["candidate"] = self.candidate
        self.files = {k: file_record(path) for k, path in files.items()}
        self.reference = self.files["fixture"]["sha256"] + ":" + self.files["libref.so"]["sha256"]
        if self.candidate and not args.dry_run:
            overlay(self.home, self.candidate, self.library, out / "candidate-home")

    def argv(self, arm, label):
        home = self.home if arm == "baseline" else self.out / "candidate-home"
        args = self.args
        command = [
            self.kbench,
            "--home",
            home,
            "--fixture",
            self.fixture,
            "--op",
            args.op,
            "--strict",
            "--no-ref",
            "--bench",
            "--bench-warm-ms",
            str(args.warm_ms),
            "--bench-reps",
            str(args.reps),
            "--bench-flush",
            str(args.flush_mib),
            "--max-bytes",
            str(args.max_mib),
            "--max-cases",
            str(args.max_cases),
            "--cache-dir",
            self.out / "ref-cache",
            "--report",
            self.out / label / "report.md",
            "-v",
        ]
        if self.library:
            command.extend(["--kernels", self.library + ":libref"])
        return list(map(str, command))

    def measure(self, session, label, arm):
        for key in list(session.env):
            if key.startswith("RADIANCE_"):
                del session.env[key]
        folder = session.run(label, self.argv(arm, label), allow_nonzero=True)
        log = (folder / "stdout.log").read_text(errors="replace")
        log += "\n" + (folder / "stderr.log").read_text(errors="replace")
        report = folder / "report.md"
        code = session.history[-1]["exit"]
        if code and not SUMMARY.search(log):
            raise ValueError(f"rad-kbench exited {code}, inspect {folder}/stderr.log")
        expected = self.candidate if arm == "candidate" else self.home / "kernels" / f"{self.library}.so"
        verify_loader(log, self.library, expected, session.device.arch)
        ceilings = load_ceilings(self.args.machine, session.device.pci) if self.args.machine else None
        trial = parse(
            report.read_text() if report.exists() else "",
            log,
            code,
            arm,
            self.args.op,
            self.library,
            self.reference,
            ceilings,
        )
        return focus(trial, self.terms)
