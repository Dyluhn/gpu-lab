"""Read the case index of a Radiance 2.9 recording without starting HIP.

The binary layout follows tools/kfixture.cpp (RKB1 v4..6, little-endian)
and abi/rad_encoding.h. This parser only inventories metadata. The engine
must still validate and actually execute each selected case.
"""

from __future__ import annotations

import math
import mmap
import re
import struct
from collections import defaultdict
from pathlib import Path


class Reader:
    def __init__(self, data):
        self.data, self.offset = data, 0

    def skip(self, size):
        old = self.offset
        self.offset += size
        if self.offset > len(self.data):
            raise ValueError(f"truncated fixture at byte {old}")
        return old

    def number(self, fmt):
        return struct.unpack_from(fmt, self.data, self.skip(struct.calcsize(fmt)))[0]

    def count(self, limit):
        n = self.number("<I")
        if n > limit:
            raise ValueError(f"invalid count {n} at byte {self.offset - 4}")
        return n

    def string(self):
        size = self.count(1 << 20)
        start = self.skip(size)
        return self.data[start : start + size].decode("utf-8")

    def flag(self):
        v = self.number("<B")
        if v > 1:
            raise ValueError("invalid operand flag")
        return v

    def operand(self, version):
        self.skip(8)  # role, dtype
        rank = self.count(6)
        dims = [self.number("<q") for _ in range(rank)]
        absent = self.flag()
        if not absent and (not dims or min(dims) <= 0):
            raise ValueError("invalid operand extent")
        self.skip(4 + 1 + 3 * 8)  # fill, flags, index range/constant and fill chunk
        if self.flag():
            # RadEncoding has two fixed strings, plane count, padding and eight RadEncPlane slots.
            self.skip(2 * 24)
            planes = self.count(8)
            self.skip(4 + 8 * 64)
            selected = self.count(8)
            if not selected or not planes:
                raise ValueError("missing encoding planes")
            for _ in range(selected):
                self.count(planes - 1)
                self.skip(16)
        if not self.flag():
            return False
        self.skip(24)  # reference size, sum of squares, nonfinite count
        self.skip(self.count(1024) * 4)
        if version >= 5:
            sketches = self.count(32)
            if sketches not in (0, 32):
                raise ValueError("invalid sketch count")
            self.skip(sketches * 8)
        return True

    def cases(self, visit=None):
        if self.data[self.skip(4) : self.offset] != b"RKB1":
            raise ValueError("expected a Radiance RKB1 fixture")
        version = self.number("<I")
        if version not in (4, 5, 6) or self.number("<I") != 1024:
            raise ValueError(f"unsupported fixture version or sampling format (v{version})")
        self.string()  # source may be private, identify fixtures by their argument path
        oracle, recorded = self.string(), self.string()
        ops = defaultdict(lambda: {"cases": 0, "with_reference": 0, "m": set()})
        self.count_offset = self.offset
        for index in range(self.count(1 << 20)):
            start = self.offset
            op = self.string()
            if not re.fullmatch(r"\w+", op):
                raise ValueError(f"invalid operation name {op[:80]!r}")
            self.skip(8)
            m = self.number("<q")
            self.string()
            if version == 4:
                self.skip(1)
            params = {}
            for _ in range(self.count(256)):
                name = self.string()
                kind, integer, real = struct.unpack_from("<Iqd", self.data, self.skip(20))
                text = self.string()
                if visit:
                    if name in params or kind not in (1, 2, 4) or not math.isfinite(real):
                        raise ValueError(f"invalid or ambiguous case parameter {name!r}")
                    params[name] = {1: str(integer), 2: text, 4: f"{real:g}"}[kind]
            references = sum(self.operand(version) for _ in range(self.count(64)))
            if visit:
                visit(index, op, params, m, references, start, self.offset)
            entry = ops[op]
            entry["cases"] += 1
            entry["with_reference"] += int(references > 0)
            entry["m"].add(m)
        if self.offset != len(self.data):
            raise ValueError("unexpected trailing fixture data")
        for entry in ops.values():
            entry["m"] = sorted(entry["m"])
        return {"version": version, "oracle": oracle, "recorded": recorded, "ops": dict(ops)}


def inventory(path: Path):
    try:
        with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return Reader(data).cases()
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def catalogue(args):
    if args.top < 1 or (args.registry and not args.source) or (args.rank is not None and not args.trace):
        raise ValueError("use a positive --top, --registry with --source and --rank with --trace")
    if args.op and not re.fullmatch(r"\w+", args.op):
        raise ValueError("expected one operation name prefix")
    paths = set()
    for entry in args.paths:
        if entry.is_dir():
            paths.update(p.resolve() for p in entry.glob("*.rkb"))
        else:
            paths.add(entry.resolve(strict=True))
    if not paths:
        raise ValueError("no .rkb files found")
    operations = defaultdict(list)
    for path in sorted(paths):
        data = inventory(path)
        for op, row in data.pop("ops").items():
            operations[op].append({"fixture": str(path), **data, **row})

    times, mappings = {}, {}
    if args.trace:
        from gpu_lab.radiance.feedback_profile import rank_profile

        trace = rank_profile(args.trace, args.rank, None)
        times = {row["op"]: row for row in trace["top"]}
    if args.source:
        from gpu_lab.radiance.feedback_impact import source_ops

        mappings = source_ops(args.source, args.registry)
    names = times.keys() if args.trace else (mappings.keys() if args.source else sorted(operations))
    names = [op for op in names if (not args.op or op.startswith(args.op)) and (not mappings or op in mappings)]
    ranked, missing = [], []
    for op in names:
        if op not in operations:
            missing.append(op)
            continue
        rows = sorted(operations[op], key=lambda r: (-r["with_reference"], r["cases"], r["fixture"]))
        entry = {
            "op": op,
            "recordings": len(rows),
            "cases": sum(r["cases"] for r in rows),
            "with_reference": sum(r["with_reference"] for r in rows),
        }
        if args.trace:
            entry.update(pct_of_site=times[op]["pct_of_site"], calls=times[op]["calls"])
        if args.source:
            entry["registrations"] = mappings[op]
        if args.full:
            entry["fixtures"] = rows
        else:
            entry["most_recorded_references"] = rows[0]
        ranked.append(entry)
    if not args.trace:
        ranked.sort(key=lambda r: (-r["with_reference"], r["op"]))
    found = sum(row["with_reference"] for row in ranked)
    report = {
        "schema": 1,
        "action": "radiance-cases",
        "verdict": "indexed" if found else "incomplete",
        "files": len(paths),
        "operations": len(ranked),
        "cases": sum(row["cases"] for row in ranked),
        "cases_with_recorded_outputs": found,
        "missing_operations": missing,
        "scope": "offline index only, operation names do not establish shape or device coverage",
        "top": ranked if args.full else ranked[: args.top],
    }
    if args.trace:
        report.update(
            rank=trace["rank"],
            window=trace["window"],
            matched_name_pct=sum(row["pct_of_site"] for row in ranked if row["with_reference"]),
        )
    if not found:
        report["reason"] = "no matching recorded outputs. Check the name, source mapping or capture new cases"
    return report


def subset(args):
    """Preserve the oracle, seeds, operand metadata and every byte of the selected answers."""
    from gpu_lab.feedback.session import file_record, save
    from gpu_lab.radiance.feedback import filters

    if args.limit is not None and args.limit < 1:
        raise ValueError("use a positive --limit or omit it for every match")
    if not re.fullmatch(r"\w+", args.op):
        raise ValueError("need an exact operation name")
    terms = filters(args.where)
    if "op" in terms or "kernel" in terms:
        raise ValueError("select --op and use only recorded geometry fields in --where")
    source = file_record(args.fixture)
    selected, matches, available = [], 0, set()

    def collect(index, op, params, m, references, start, end):
        nonlocal matches
        if op != args.op:
            return
        available.update(params)
        if any(params.get(k) != v for k, v in terms.items()):
            return
        matches += 1
        if args.limit is not None and len(selected) >= args.limit:
            return
        if not references:
            raise ValueError(f"recorded case {index} has no reference output")
        selected.append((index, start, end))

    out = args.out.resolve()
    if args.out.is_symlink() or out.exists():
        raise ValueError("--out must be a new directory")
    with args.fixture.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        reader = Reader(data)
        meta = reader.cases(collect)
        result = {
            "schema": 1,
            "action": "radiance-slice",
            "op": args.op,
            "where": terms,
            "source": source,
            "oracle": meta["oracle"],
            "matched": matches,
            "selected": len(selected),
            "recorded_for_op": meta["ops"].get(args.op, {}).get("cases", 0),
            "scope": "selected recorded cases only, replay still required",
        }
        if not selected:
            return dict(
                result,
                verdict="incomplete",
                reason=f"no matching {args.op} recording. Available parameters: {sorted(available)}",
            )
        if args.dry_run:
            return dict(result, verdict="planned")
        out.mkdir(parents=True, mode=0o700)
        fixture = out / "subset.rkb"
        with fixture.open("xb") as destination:
            destination.write(data[: reader.count_offset])
            destination.write(struct.pack("<I", len(selected)))
            for _, start, end in selected:
                destination.write(data[start:end])
    checked = inventory(fixture)
    if (
        checked["ops"][args.op]["with_reference"] != len(selected)
        or checked["oracle"] != meta["oracle"]
        or file_record(args.fixture) != source
    ):
        raise ValueError("source changed or the selected records could not be verified")
    result.update(verdict="selected", fixture=file_record(fixture), result=str(out / "result.json"))
    save(out / "result.json", dict(result, source_indices=[i for i, _, _ in selected]))
    return result
