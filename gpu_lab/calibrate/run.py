"""Low-level HIP benchmark builder and profile updater. Use 'gpu-lab calibrate' for guarded measurements.
Here --dry-run compiles benchmarks without executing them."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

from gpu_lab import __version__
from gpu_lab.paths import ROOT

METRICS = {
    "stream": ("stream_gbps",),
    "h2d": ("host_to_device_gbps",),
    "wmmapeak": tuple(f"matrix_tflops.{d}" for d in ("fp8", "iu8", "bf16", "fp16")),
    "dispatch": ("dispatch_us", "graph_dispatch_us"),
    "peer": tuple(f"link_gbps.{d}" for d in ("a_to_b", "b_to_a", "bidirectional")),
}


KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")
# Metrics an architecture has no hardware form of; a benchmark reports them as SKIP, never as a number.
SKIPPABLE = frozenset({"matrix_tflops.fp8"})


def parse_skips(benchmark: str, output: str) -> dict[str, str]:
    """SKIP <metric>=<reason>: a metric the card cannot measure (fp8 WMMA on gfx11)."""
    skips = {}
    for line in output.splitlines():
        if not line.startswith("SKIP"):
            continue
        match = re.fullmatch(r"SKIP ([a-z0-9_.]+)=([a-z0-9_]+)", line)
        if not match:
            raise ValueError(f"{benchmark}: malformed skip {line!r}")
        name, reason = match.groups()
        if name not in METRICS[benchmark] or name not in SKIPPABLE:
            raise ValueError(f"{benchmark}: metric {name} cannot be skipped")
        if name in skips:
            raise ValueError(f"{benchmark}: duplicate skip {name}")
        skips[name] = reason
    return skips


def parse_output(benchmark: str, output: str) -> dict[str, float]:
    """Accept exactly one finite positive RESULT per expected metric, or a SKIP for a skippable one."""
    values = {}
    skips = parse_skips(benchmark, output)
    for line in output.splitlines():
        if not line.startswith("RESULT"):
            continue
        match = re.fullmatch(r"RESULT ([a-z0-9_.]+)=([^\s]+)", line)
        if not match:
            raise ValueError(f"{benchmark}: malformed result {line!r}")
        name, raw = match.groups()
        if name not in METRICS[benchmark]:
            raise ValueError(f"{benchmark}: unknown result {name}")
        if name in values:
            raise ValueError(f"{benchmark}: duplicate result {name}")
        if name in skips:
            raise ValueError(f"{benchmark}: {name} is both a result and a skip")
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(f"{name}: invalid number {raw!r}") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name}: expected a finite positive number, got {raw}")
        values[name] = value
    missing = set(METRICS[benchmark]) - values.keys() - skips.keys()
    if missing:
        raise ValueError(f"{benchmark}: missing result {', '.join(sorted(missing))}")
    return values


def find_hipcc() -> str:
    found = shutil.which("hipcc")
    if not found and os.environ.get("ROCM_PATH"):
        found = shutil.which(str(Path(os.environ["ROCM_PATH"]) / "bin" / "hipcc"))
    if not found:
        raise ValueError("hipcc not found on PATH or at ROCM_PATH/bin/hipcc")
    return found


ARCH = re.compile(r"gfx1[12][0-9a-f]{2}")


def gfx_name(target_version: int) -> str:
    """KFD gfx_target_version (major*10000 + minor*100 + stepping) -> ISA name: 110003 -> gfx1103."""
    major, minor, step = target_version // 10000, target_version // 100 % 100, target_version % 100
    return f"gfx{major}{minor:x}{step:x}"


def kfd_gpu(pci: str, kfd: Path = KFD_NODES) -> dict | None:
    """The KFD topology entry of a PCI device: its ROCr ordinal (index among GPU nodes, the order
    ROCR_VISIBLE_DEVICES counts in), ISA name and unique_id. None when no node matches."""
    domain, bus, rest = pci.split(":")
    slot, function = rest.split(".")
    location = (int(bus, 16) << 8) | (int(slot, 16) << 3) | int(function)
    try:
        nodes = sorted((n for n in kfd.iterdir() if n.name.isdigit()), key=lambda n: int(n.name))
    except OSError:
        return None
    ordinal = 0
    for node in nodes:
        try:
            props = dict(line.split() for line in (node / "properties").read_text().splitlines()
                         if len(line.split()) == 2)
        except (OSError, ValueError):
            continue
        version = int(props.get("gfx_target_version", "0"))
        if not version:
            continue   # a CPU node
        if int(props.get("location_id", "-1")) == location and int(props.get("domain", "0")) == int(domain, 16):
            return {"ordinal": ordinal, "arch": gfx_name(version),
                    "unique_id": int(props.get("unique_id", "0"))}
        ordinal += 1
    return None


def detect_arch(pci: str, kfd: Path = KFD_NODES) -> str:
    node = kfd_gpu(pci, kfd)
    if node is None:
        raise ValueError(f"{pci}: no KFD topology node; pass --arch gfxNNNN")
    if not ARCH.fullmatch(node["arch"]):
        raise ValueError(f"{pci}: {node['arch']} is not RDNA 3 (gfx11xx) or RDNA 4 (gfx12xx); "
                         "WMMA calibration needs one of those")
    return node["arch"]


def arch_flag(raw: str) -> str:
    value = raw.lower()
    if not ARCH.fullmatch(value):
        raise argparse.ArgumentTypeError(f"--arch {raw!r}: expected an RDNA 3/4 ISA such as gfx1100, "
                                         "gfx1103, gfx1151, gfx1200 or gfx1201")
    return value


def hip_runtime_dirs(compiler: str) -> list[str]:
    """The directory holding libamdhip64 for this compiler: $ROCM_PATH/lib, else <hipcc>/../lib."""
    candidates = []
    if os.environ.get("ROCM_PATH"):
        candidates.append(Path(os.environ["ROCM_PATH"]) / "lib")
    candidates.append(Path(compiler).resolve().parent.parent / "lib")
    for lib in candidates:
        if any(lib.glob("libamdhip64.so*")):
            return [str(lib)]
    return []


def build_benchmarks(directory: Path, archs: list[str], names: list[str] | None = None) -> dict[str, Path]:
    compiler = find_hipcc()
    directory.mkdir(parents=True, exist_ok=True)
    binaries = {}
    offload = [f"--offload-arch={a}" for a in sorted(set(archs))]
    # Run against the HIP runtime the binaries were built with (a pip/TheRock ROCm is not on the loader path).
    offload += [f"-Wl,-rpath,{lib}" for lib in hip_runtime_dirs(compiler)]
    for name in names or list(METRICS):
        binary = (directory / name).resolve()
        command = [compiler, "-O3", "-std=c++17", *offload,
                   str(ROOT / "calibrate" / f"{name}.hip"), "-o", str(binary)]
        print("BUILD " + shlex.join(command), flush=True)
        log = directory / f"{name}.build.log"
        with log.open("w") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise ValueError(f"hipcc: {name}.hip build failed; see {log}")
        binaries[name] = binary
    return binaries


def pci_address(raw: str) -> str:
    value = raw.lower()
    if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", value):
        raise argparse.ArgumentTypeError(f"PCI address {raw!r}: expected domain:bus:slot.function")
    return value


def gpu_uuid(pci: str, sysfs: Path = Path("/sys/bus/pci/devices"), kfd: Path = KFD_NODES) -> str:
    """The ROCR_VISIBLE_DEVICES selector for one PCI device: its UUID (GPU-<unique_id>) when the
    driver reports one, else its ROCr ordinal from the KFD topology. APUs and some iGPUs (gfx1103,
    gfx1151, gfx1036) report unique_id 0 or none. Either way the benchmark checks the PCI address of
    what it sees against GPU_LAB_EXPECT_PCI before measuring, so a wrong selector fails, not lies."""
    path = sysfs / pci / "unique_id"
    try:
        raw = path.read_text().strip()
    except OSError:
        raw = ""
    if re.fullmatch(r"(?:0x)?[0-9a-fA-F]{1,16}", raw) and int(raw, 16) != 0:
        return f"GPU-{int(raw, 16):016x}"
    node = kfd_gpu(pci, kfd)
    if node is None:
        raise ValueError(f"{pci}: unique_id {raw or 'absent'!r} and no KFD topology node; cannot isolate device")
    return str(node["ordinal"])


def snapshot(pci: str, sysfs: Path = Path("/sys/bus/pci/devices")) -> dict:
    base = sysfs / pci
    fields = {
        "clocks": [base / "pp_dpm_sclk", base / "pp_dpm_mclk",
                   *sorted(base.glob("hwmon/hwmon*/freq*_input"))],
        "power_cap": sorted(base.glob("hwmon/hwmon*/power1_cap")),
        "performance_level": [base / "power_dpm_force_performance_level"],
    }
    result = {}
    for field, paths in fields.items():
        result[field] = {}
        for path in paths:
            try:
                result[field][str(path.relative_to(base))] = path.read_text().strip()
            except OSError:
                continue
        if not result[field]:
            result[field] = "unavailable"
    return result


def git_output(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True, stderr=subprocess.DEVNULL,
                                   timeout=10).strip()


def source_version() -> str:
    """An installed wheel has release provenance, never the caller's Git HEAD."""
    if (ROOT / ".git").exists():
        try:
            commit = git_output("rev-parse", "HEAD")
            dirty = git_output("status", "--porcelain", "--", "gpu_lab", "calibrate", "bin")
            return commit + ("+dirty" if dirty else "")
        except (OSError, subprocess.SubprocessError):
            pass
    return f"gpu-lab {__version__}"


def blob_hash(relative: str) -> str:
    """git's blob id of a file, computed directly so provenance works in an export without git."""
    data = (ROOT / relative).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def provenance(name: str, cards: list[str], sensors: dict, output: str, commit: str) -> dict:
    source = f"calibrate/{name}.hip"
    method = {"benchmark": source, "blob": blob_hash(source),
              "header_blob": blob_hash("calibrate/bench.hpp"),
              "pci": cards, "sysfs": sensors,
              "runtime_sensors": [s for s in output.splitlines() if s.startswith("SENSOR ")]}
    return {"measured_at": datetime.now(timezone.utc).isoformat(),
            "method": json.dumps(method, sort_keys=True), "commit": commit}


def put_metric(record: dict, name: str, entry: dict) -> None:
    if name.startswith("matrix_tflops."):
        record.setdefault("matrix_tflops", {})[name.split(".", 1)[1]] = entry
    else:
        record[name] = entry


def select_calibration(cards: dict, pairs: dict, primary: str) -> dict:
    if primary not in cards:
        raise ValueError(f"primary {primary}: no card measurements")
    selected = {}
    for name in ("stream_gbps", "host_to_device_gbps"):
        selected[name] = min((card[name] for card in cards.values()), key=lambda e: e["value"])
    for name in ("matrix_tflops", "dispatch_us", "graph_dispatch_us"):
        if name == "graph_dispatch_us" and name in cards[primary].get("skipped", {}):
            continue
        selected[name] = cards[primary][name]
    if cards[primary].get("skipped"):
        selected["skipped"] = cards[primary]["skipped"]
    if pairs:
        selected["link_gbps"] = min((pair["link_gbps"] for pair in pairs.values()),
                                    key=lambda e: e["value"])
    return selected


def merge_machine(path: Path, calibration: dict, cards: dict, pairs: dict) -> Path | None:
    """Preserve every unrelated top-level key; back up original bytes, then replace atomically."""
    original = path.read_bytes() if path.exists() else None
    machine = json.loads(original) if original is not None else {}
    if not isinstance(machine, dict):
        raise ValueError(f"{path}: machine JSON must be an object")
    machine["calibration"] = calibration
    machine["calibration_cards"] = {"cards": cards, "pairs": pairs}
    serialized = json.dumps(machine, indent=2, allow_nan=False) + "\n"
    backup = None
    if original is not None:
        backup = path.with_name(f"{path.name}.bak.{time.time_ns()}")
        with backup.open("xb") as stream:
            stream.write(original)
            stream.flush()
            os.fsync(stream.fileno())
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.",
                                     delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    return backup


def guard_command(binary: Path, cards: list[str], results: Path, args: list[str]) -> list[str]:
    label = binary.name + "-" + "_".join(cards)
    return [str(ROOT / "bin" / "gpu-guard"), "run", "--job-name", label,
            "--log-dir", str(results), "--alert-file", str(results / f"{label}.ALERT"),
            "--", str(binary), *args]


def run_measurement(name: str, cards: list[str], binary: Path, args: list[str],
                    results: Path, commit: str, dry_run: bool) -> dict:
    command = guard_command(binary, cards, results, args)
    env = os.environ.copy()
    for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        env.pop(key, None)
    # Dry-run does not read GPU sysfs or initialize a HIP runtime.
    visible = ",".join(f"<UUID-for-{pci}>" if dry_run else gpu_uuid(pci) for pci in cards)
    env.update(ROCR_VISIBLE_DEVICES=visible, GPU_LAB_EXPECT_PCI=",".join(cards))
    print(shlex.join(["env", "-u", "HIP_VISIBLE_DEVICES", "-u", "CUDA_VISIBLE_DEVICES",
                      "-u", "GPU_DEVICE_ORDINAL", f"ROCR_VISIBLE_DEVICES={visible}",
                      f"GPU_LAB_EXPECT_PCI={env['GPU_LAB_EXPECT_PCI']}", *command]), flush=True)
    if dry_run:
        return {}
    before = {pci: snapshot(pci) for pci in cards}
    log = results / (name + "-" + "_".join(cards) + ".log")
    with log.open("w") as stream:
        result = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError(f"{name}: gpu-guard run failed ({result.returncode}); see {log}")
    output = log.read_text()
    values = parse_output(name, output)
    skips = parse_skips(name, output)
    sensors = {"before": before, "after": {pci: snapshot(pci) for pci in cards}}
    entry = provenance(name, cards, sensors, output, commit)
    method = json.loads(entry["method"])
    method["command"] = command
    entry["method"] = json.dumps(method, sort_keys=True)
    record = {}
    for metric, value in values.items():
        print(f"{','.join(cards)} {metric}={value:.9g}", flush=True)
        put_metric(record, metric, {"value": value, **entry})
    for metric, reason in skips.items():
        print(f"{','.join(cards)} {metric} skipped: {reason}", flush=True)
        record.setdefault("skipped", {})[metric] = reason
    if name == "peer":
        record = {k.split(".")[1] + "_gbps": v for k, v in record.items()}
        record["link_gbps"] = min(record.values(), key=lambda e: e["value"])
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gpu-lab calibrate raw", description=__doc__)
    parser.add_argument("--cards", nargs="+", required=True, type=pci_address, help="PCI addresses")
    parser.add_argument("--primary", required=True, type=pci_address, help="matrix/dispatch card PCI")
    parser.add_argument("--results", required=True, type=Path, help="new raw log/build directory")
    parser.add_argument("--machine", required=True, type=Path, help="machine JSON to merge and back up")
    parser.add_argument("--seconds", type=float, default=3.0, help="WMMA seconds per warm/timed window")
    parser.add_argument("--arch", type=arch_flag, action="append",
                        help="ISA to build for (gfx1100, gfx1103, gfx1151, gfx1200, gfx1201, ...); repeat for "
                             "mixed cards. Default: detected per card from the KFD topology")
    parser.add_argument("--dry-run", action="store_true", help="compile and print plan; no HIP execution")
    args = parser.parse_args(argv)
    try:
        if args.primary not in args.cards:
            raise ValueError(f"--primary {args.primary}: not in --cards")
        if len(set(args.cards)) != len(args.cards):
            raise ValueError("--cards: duplicate PCI address")
        if not math.isfinite(args.seconds) or args.seconds <= 0:
            raise ValueError("--seconds: must be finite and positive")
        find_hipcc()
        if args.results.exists():
            raise ValueError(f"--results {args.results}: already exists; use a new results directory")
        if not args.machine.parent.is_dir():
            raise ValueError(f"--machine {args.machine}: parent directory does not exist")
        if args.machine.exists() and not isinstance(json.loads(args.machine.read_text()), dict):
            raise ValueError(f"--machine {args.machine}: expected a JSON object")
        args.results = args.results.resolve()
        archs = args.arch or sorted({detect_arch(pci) for pci in args.cards})
        print("ARCH " + ",".join(archs), flush=True)
        names = [n for n in METRICS if n != "peer" or len(args.cards) >= 2]
        if len(args.cards) < 2:
            print("SKIP peer: link_gbps needs two or more --cards; single-card machines run tp=1", flush=True)
        binaries = build_benchmarks(args.results / "build", archs, names)
        commit = source_version()
        cards, pairs = {}, {}
        for pci in args.cards:
            cards[pci] = {}
            for name in ("stream", "h2d", "wmmapeak", "dispatch"):
                options = ["0", str(args.seconds)] if name == "wmmapeak" else []
                cards[pci].update(run_measurement(name, [pci], binaries[name], options,
                                                  args.results, commit, args.dry_run))
        for pair in itertools.combinations(args.cards, 2):
            pairs[",".join(pair)] = run_measurement("peer", list(pair), binaries["peer"],
                                                    ["0", "1"], args.results, commit, args.dry_run)
        if not args.dry_run:
            selected = select_calibration(cards, pairs, args.primary)
            backup = merge_machine(args.machine, selected, cards, pairs)
            print(f"WROTE {args.machine}; backup={backup}")
        else:
            print(f"DRY-RUN: would merge {args.machine}; no GPU commands executed")
        return 0
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"gpu-lab calibrate raw: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
