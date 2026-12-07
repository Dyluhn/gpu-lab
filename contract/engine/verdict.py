"""Pure rules over cells: efficiency floor, cliff between neighbours, throughput drop and ratio bars; the overall
verdict; and the merge of several results (contract/README.md, "Results and verdict").

A cell is one rule judged at one operating point. Its key is (check, point, rule)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

STATUSES = ("pass", "fail", "skip", "untested")
EXIT_CODES = {"pass": 0, "fail": 1, "incomplete": 3}
USAGE_EXIT = 2
FLOOR_ABOVE = "floor above measured: a ceiling, the bits or the workload is wrong"
EPSILON = 1e-9  # float noise in a difference of two efficiencies is not a cliff


class MergeError(ValueError):
    """Results that cannot be merged (different contracts, or not a result file)."""


@dataclass
class Cell:
    check: str
    point: str
    rule: str
    status: str
    value: float | str | None = None
    bar: str | None = None
    reason: str = ""
    evidence: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"cell status {self.status!r} (known: {', '.join(STATUSES)})")

    @property
    def key(self) -> tuple[str, str, str]:
        return self.check, self.point, self.rule

    def to_dict(self) -> dict:
        return asdict(self)

    def line(self) -> str:
        value = f"{self.value:.4g}" if isinstance(self.value, float) else self.value
        parts = [f"{self.check} {self.point} {self.rule}: {self.status}"]
        if value is not None:
            parts.append(f"{value}" + (f" (bar {self.bar})" if self.bar else ""))
        if self.reason:
            parts.append(f"- {self.reason}")
        return " ".join(parts)


def efficiency_cell(check: str, point: str, efficiency: float | None, bar: float, missing: str = "",
                    evidence: dict | None = None, status_if_missing: str = "skip") -> Cell:
    """efficiency = SOL floor / measured time. Above 1 the instrument is wrong, and that must not pass."""
    evidence = evidence or {}
    if efficiency is None:
        return Cell(check, point, "efficiency", status_if_missing, None, f">= {bar}", missing, evidence)
    if efficiency > 1.0:
        return Cell(check, point, "efficiency", "fail", efficiency, f">= {bar}", FLOOR_ABOVE, evidence)
    ok = efficiency >= bar
    reason = "" if ok else f"efficiency {efficiency:.3f} is below {bar}"
    return Cell(check, point, "efficiency", "pass" if ok else "fail", efficiency, f">= {bar}", reason, evidence)


def at_most(check: str, point: str, rule: str, value: float | None, bar: float, missing: str = "",
            evidence: dict | None = None, status_if_missing: str = "skip") -> Cell:
    if value is None:
        return Cell(check, point, rule, status_if_missing, None, f"<= {bar}", missing, evidence or {})
    ok = value <= bar + EPSILON
    reason = "" if ok else f"{rule} {value:.4g} is above {bar}"
    return Cell(check, point, rule, "pass" if ok else "fail", value, f"<= {bar}", reason, evidence or {})


def at_least(check: str, point: str, rule: str, value: float | None, bar: float, missing: str = "",
             evidence: dict | None = None, status_if_missing: str = "skip") -> Cell:
    if value is None:
        return Cell(check, point, rule, status_if_missing, None, f">= {bar}", missing, evidence or {})
    ok = value >= bar - EPSILON
    reason = "" if ok else f"{rule} {value:.4g} is below {bar}"
    return Cell(check, point, rule, "pass" if ok else "fail", value, f">= {bar}", reason, evidence or {})


def cliff_cells(check: str, series: list[tuple[str, float | None, str]], cliff: float) -> list[Cell]:
    """series: (point, efficiency or None, why it is missing), in the contract's order. Each point after the first
    is compared with the nearest earlier point that has an efficiency; a drop larger than `cliff` fails."""
    cells, previous = [], None
    for i, (point, efficiency, missing) in enumerate(series):
        if efficiency is None:
            if i:
                cells.append(Cell(check, point, "cliff", "skip", None, f"<= {cliff}", missing))
            continue
        if previous is None:
            if i:
                cells.append(Cell(check, point, "cliff", "skip", None, f"<= {cliff}",
                                  "no earlier point has an efficiency to compare with"))
        else:
            name, before = previous
            drop = before - efficiency
            ok = drop <= cliff + EPSILON
            reason = "" if ok else (f"efficiency fell {drop:.3f} from {name} ({before:.3f}) to {point} "
                                    f"({efficiency:.3f}); at most {cliff} allowed")
            cells.append(Cell(check, point, "cliff", "pass" if ok else "fail", drop, f"<= {cliff}", reason,
                              {"from": name, "from_efficiency": before, "efficiency": efficiency}))
        previous = (point, efficiency)
    return cells


def drop_cells(check: str, series: list[tuple[str, float | None, str]], drop: float) -> list[Cell]:
    """series: (point, aggregate tok/s or None, why missing). Going to the next point, tok/s may fall by at most
    `drop` (a fraction) of the nearest earlier measured point's."""
    cells, previous = [], None
    for i, (point, tps, missing) in enumerate(series):
        if tps is None:
            if i:
                cells.append(Cell(check, point, "throughput", "skip", None, f">= {1 - drop:g}", missing))
            continue
        if previous is not None:
            name, before = previous
            ratio = tps / before if before > 0 else 0.0
            ok = ratio >= 1 - drop - EPSILON
            reason = "" if ok else (f"aggregate tok/s fell from {before:.1f} at {name} to {tps:.1f} at {point} "
                                    f"(x{ratio:.3f}); at most {drop:.0%} drop allowed")
            cells.append(Cell(check, point, "throughput", "pass" if ok else "fail", ratio, f">= {1 - drop:g}",
                              reason, {"from": name, "from_tok_s": before, "tok_s": tps}))
        elif i:
            cells.append(Cell(check, point, "throughput", "skip", None, f">= {1 - drop:g}",
                              "no earlier point has a throughput to compare with"))
        previous = (point, tps)
    return cells


def verdict(cells: list[Cell]) -> str:
    """fail if any cell failed; else incomplete if any was skipped or untested (or there are none); else pass."""
    statuses = {c.status for c in cells}
    if "fail" in statuses:
        return "fail"
    if not cells or statuses & {"skip", "untested"}:
        return "incomplete"
    return "pass"


def counts(cells: list[Cell]) -> dict[str, int]:
    return {status: sum(c.status == status for c in cells) for status in STATUSES}


def cells_from(result: dict, name: str = "result") -> list[Cell]:
    if not isinstance(result, dict) or not isinstance(result.get("cells"), list):
        raise MergeError(f"{name}: not a contract result (no 'cells' list)")
    try:
        return [Cell(**c) for c in result["cells"]]
    except (TypeError, ValueError) as e:
        raise MergeError(f"{name}: a cell is malformed: {e}") from None


def merge(results: list[tuple[str, dict]]) -> list[Cell]:
    """Results of one contract run against different server variants (spec off and on, say), and of tier files that
    measure the checks the others leave out (full.yaml and soak.yaml). Per cell key: a failure anywhere fails; else a
    pass anywhere passes; else the first run's skip or untested stands. A whole check left out of a run (one untested
    cell, point and rule "*") is covered by another run's cells of that check. A check measured under two different
    contract files (fast's decode and full's: different points and bars) is refused."""
    loaded = [(name, (r.get("contract") or {}).get("sha256") if isinstance(r, dict) else None, cells_from(r, name))
              for name, r in results]
    files: dict[str, dict] = {}
    for name, sha, cells in loaded:
        for c in cells:
            if (c.point, c.rule) != ("*", "*"):
                files.setdefault(c.check, {})[sha] = name
    mixed = next(((check, names) for check, names in files.items() if len(names) > 1), None)
    if mixed:
        listed = ", ".join(f"{name}: {sha}" for sha, name in mixed[1].items())
        raise MergeError(f"{mixed[0]} was measured under different contract files ({listed}); merge runs of one "
                         "contract, plus tier files whose checks it leaves out")
    measured = set(files)
    merged: dict[tuple, Cell] = {}
    for name, _, cells in loaded:
        for cell in cells:
            if (cell.point, cell.rule) == ("*", "*") and cell.status == "untested" and cell.check in measured:
                continue
            cell.evidence = {**cell.evidence, "from_result": name}
            have = merged.get(cell.key)
            if have is None or _rank(cell) > _rank(have):
                merged[cell.key] = cell
    return list(merged.values())


def _rank(cell: Cell) -> int:
    return {"fail": 3, "pass": 2}.get(cell.status, 0)
