"""Ownership and provenance for explicitly selected devices."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path

from gpu_lab.calibrate.run import select_calibration
from gpu_lab.feedback.devices import Device, discover, group_environment, select
from gpu_lab.hardware import pinning
from gpu_lab.paths import ROOT
from gpu_lab.sol.ceilings import card_ceilings, parse_calibration


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_object(path: Path) -> dict:
    """Reject ambiguous evidence, including duplicate fields in nested worker cases."""

    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate key {key!r} in {path}")
            obj[key] = value
        return obj

    def finite(raw):
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"non-finite number in {path}")
        return value

    data = json.loads(path.read_text(), object_pairs_hook=unique, parse_constant=finite, parse_float=finite)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"expected a nonempty JSON object in {path}")
    return data


def file_record(path: Path):
    supplied = path.absolute()
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"expected a regular file: {path}")
    before = path.stat()
    hashed = digest(path)
    after = path.stat()
    if before.st_ino != after.st_ino or before.st_ctime_ns != after.st_ctime_ns or supplied.resolve() != path:
        raise ValueError(f"file changed while reading: {supplied}")
    record = {
        "path": str(path),
        "sha256": hashed,
        "bytes": after.st_size,
        "inode": after.st_ino,
        "ctime_ns": after.st_ctime_ns,
    }
    if supplied != path:
        record["input"] = str(supplied)
    return record


def hip_library() -> str:
    if "ROCM_PATH" in os.environ:
        for subdir in ("lib", "lib64"):
            library = Path(os.environ["ROCM_PATH"]) / subdir / "libamdhip64.so"
            if library.is_file():
                return str(library.absolute())
    return "libamdhip64.so"


def failure_detail(folder: Path) -> str:
    """Prefer the first specific diagnostic over a later generic shutdown line."""
    last = ""
    for name in ("stderr.log", "stdout.log"):
        with (folder / name).open(errors="replace") as stream:
            for raw in stream:
                line = raw.strip()
                if line.startswith(("E ", "error:", "error ", "fatal:", "FATAL", "FAIL")):
                    return line[:400]
                if line:
                    last = line[:400]
        if last:
            break
    return last or "no diagnostic output"


@contextlib.contextmanager
def reserve(device: Device, extra_locks=(), additional=()):
    """Never stop services, wait for a queued job or fall back to another card."""
    base = Path(os.environ.get("XDG_RUNTIME_DIR") or Path.home() / ".cache/gpu-lab")
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    locks = [base / f"gpu-lab-{d.pci}.lock" for d in (device, *additional)]
    locks.extend(extra_locks)
    with contextlib.ExitStack() as stack:
        for path in sorted({p.resolve() for p in locks}):
            # Advisory locking only. No truncation and no lock-file deletion on unlock.
            stream = stack.enter_context(path.open("a"))
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"device is reserved: {path}") from exc
        yield


def execute(cmd, env, directory: Path, timeout: float, *, stdin: bytes | None = None) -> int:
    """Bound the entire owned command group, including descendants of the guard."""
    with (directory / "stdout.log").open("wb") as out, (directory / "stderr.log").open("wb") as err:
        source = subprocess.PIPE if stdin is not None else subprocess.DEVNULL
        p = subprocess.Popen(cmd, stdin=source, stdout=out, stderr=err, env=env, start_new_session=True)
        try:
            if stdin is not None:
                p.communicate(input=stdin, timeout=timeout)
                return p.returncode
            return p.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGTERM)
            # The wrapper can exit before the workload is finished releasing its context.
            until = time.monotonic() + 5
            while time.monotonic() < until:
                p.poll()
                try:
                    os.killpg(p.pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise ValueError(f"timed out after {timeout:g} seconds, see {directory}") from exc


class Session:
    def __init__(self, device: Device, out: Path, idle_mib: int, timeout: float, additional=()):
        self.device = device
        self.devices = (device, *additional)
        self.pci = ",".join(d.pci for d in self.devices)
        self.arch = ",".join(d.arch for d in self.devices)
        self.out = out
        self.idle_mib = idle_mib
        self.timeout = timeout
        self.backend = device.backend
        self._bound = None
        if self.backend == "amd":
            self.env = group_environment(self.devices, dict(os.environ))
        else:
            if additional:
                raise ValueError("only one device is supported for this backend")
            self.env = dict(os.environ)
            pinning.check_parent(self.backend, self.env)
        self.env["GPU_LAB_BACKEND"] = self.backend
        self.env["GPU_LAB_NATIVE"] = str(pinning.PROBE)
        lib = hip_library() if self.backend == "amd" else ""
        self.library = lib
        if Path(lib).is_absolute():
            old = self.env.get("LD_LIBRARY_PATH", "")
            self.env["LD_LIBRARY_PATH"] = str(Path(lib).parent) + (os.pathsep + old if old else "")
        self.env["GPU_LAB_PYTHON"] = sys.executable
        self.env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.identity = None
        self.history = []

    def probe(self):
        if self.backend == "amd":
            command = [sys.executable, Path(__file__).with_name("probe.py"), self.library]
        else:
            self.device.ready(self.idle_mib, wait_s=2)
            self.env = pinning.bind(self.backend, self.pci, self.env, self.timeout)
            self._bound = self.env.copy()
            command = [sys.executable, "-I", pinning.PROBE, self.backend]
        folder = self.run("identity", command)
        observed = load_object(folder / "stdout.log")
        runtime = {"amd": "hip", "nvidia": "cuda", "intel": "level_zero"}[self.backend]
        if (
            type(observed.get("visible")) is not int
            or observed["visible"] != len(self.devices)
            or observed.get("pci") != self.pci
            or type(observed.get(runtime)) is not int
            or observed[runtime] <= 0
        ):
            raise ValueError(f"{runtime.upper()} did not confirm the selected GPUs in the requested order")
        if self.backend != "amd":
            if observed.get("backend") != self.backend or not observed.get("runtime_key"):
                raise ValueError("driver did not identify the selected hardware")
            if self.backend == "intel" and self.arch != observed.get("arch"):
                raise ValueError("PCI and Level Zero device IDs disagree")
            self.arch = observed["arch"]
            self.env["GPU_LAB_RUNTIME_KEY"] = observed["runtime_key"]
            self._bound = self.env.copy()
        self.identity = {
            **observed,
            "backend": self.backend,
            "device_key": ",".join(d.fingerprint() for d in self.devices),
            "arch": self.arch,
            "kernel": platform.release(),
            "links": [link for d in self.devices for link in d.links()],
        }
        return self.identity

    def run(self, label: str, argv, *, allow_nonzero=False, stdin=None) -> Path:
        if self.identity is None and label != "identity":
            raise ValueError("device identity must be confirmed before a workload")
        current = discover(self.device.root, backend=self.backend)
        live = tuple(select(current, str(d.ordinal), d.pci) for d in self.devices)
        if live != self.devices:
            raise ValueError("GPU identity changed mid-session")
        expected = group_environment(live, self.env) if self.backend == "amd" else self._bound
        if self.env != expected:
            raise ValueError("unexpected device mask before invocation")
        samples = {d.pci: d.ready(self.idle_mib, wait_s=2) for d in live}
        folder = self.out / label
        folder.mkdir(mode=0o700)
        args = list(map(str, argv))
        alert = folder / "ALERT"
        guard = [
            str(ROOT / "bin/gpu-guard"),
            "run",
            "--job-name",
            f"feedback-{label}",
            "--log-dir",
            str(folder),
            "--alert-file",
            str(alert),
        ]
        if self.backend != "amd":
            guard.extend(["--backend", self.backend])
        for d in live:
            key = d.card if self.backend == "amd" else d.pci
            guard.extend(["--vram-limit", f"{key}={int(samples[d.pci]['total_bytes'] * 0.95)}"])
        guard.append("--")
        before = samples if len(live) > 1 else samples[self.pci]
        record = {"label": label, "argv": args, "before": before, "path": str(folder)}
        self.history.append(record)
        save(folder / "invocation.json", record)
        start = time.monotonic()
        try:
            options = {"stdin": stdin} if stdin is not None else {}
            rc = execute(guard + args, self.env, folder, self.timeout, **options)
            record["exit"] = rc
        finally:
            try:
                after = {d.pci: d.sample() for d in live} if len(live) > 1 else self.device.sample()
            except (ValueError, OSError) as exc:
                after = {"unavailable": str(exc)}
            record.update(elapsed_s=round(time.monotonic() - start, 4), after=after)
            save(folder / "invocation.json", record)
        if alert.exists():
            raise ValueError(f"GPU guard stopped {label}, see {alert}")
        if rc and not allow_nonzero:
            raise ValueError(f"{label} exited {rc}: {failure_detail(folder)} (see {folder})")
        for d in live:
            d.ready(self.idle_mib, wait_s=3)
        return folder


def calibrate(session: Session, seconds: float):
    """Keep existing profiles intact. Only explicitly selected devices can take part."""
    card = session.device
    machine = session.out / "machine.json"
    if session.backend == "amd":
        session.run(
            "measure",
            [
                ROOT / "bin/gpu-lab-calibrate",
                "--cards",
                *session.pci.split(","),
                "--primary",
                card.pci,
                "--machine",
                machine,
                "--results",
                session.out / "raw",
                "--seconds",
                str(seconds),
            ],
        )
        data = load_object(machine)
    else:
        from gpu_lab.hardware.validation import torch_profile

        data = torch_profile(session, seconds)
    data.update(kernel_card=card.pci, feedback_identity=session.identity)
    verify_scope(data, session.pci.split(","))
    save(machine, data)
    return {
        "machine": str(machine),
        **{
            name: data["calibration"][name]["value"]
            for name in ("stream_gbps", "host_to_device_gbps", "dispatch_us", "link_gbps")
            if name in data["calibration"]
        },
    }


def verify_scope(data: dict, addresses: list[str]):
    records = data.get("calibration_cards")
    if not isinstance(records, dict) or not records:
        raise ValueError("missing calibration card records")
    cards, pairs = records.get("cards"), records.get("pairs")
    expected = {",".join(pair) for pair in combinations(addresses, 2)}
    if (
        not isinstance(cards, dict)
        or not isinstance(pairs, dict)
        or set(cards) != set(addresses)
        or set(pairs) != expected
    ):
        raise ValueError("calibration scope differs from the ordered selection")
    for pci in addresses:
        measurements = card_ceilings(data, pci)
        for name in ("stream_gbps", "host_to_device_gbps", "dispatch_us"):
            measurements.need(name)
        if data.get("feedback_identity", {}).get("backend") in {"nvidia", "intel"}:
            measurements.need("matrix_tflops.fp16")
            if "graph_dispatch_us" not in measurements.skipped:
                measurements.need("graph_dispatch_us")
        else:
            measurements.need("graph_dispatch_us")
    for pair in pairs.values():
        parse_calibration({"calibration": pair}).need("link_gbps")
    if data.get("calibration") != select_calibration(cards, pairs, addresses[0]):
        raise ValueError("calibration aggregate is inconsistent with its card records")


def verify_machine(machine: Path, identity: dict):
    data = load_object(machine)
    addresses = identity["pci"].split(",")
    if data.get("kernel_card") != addresses[0]:
        raise ValueError("calibration is for another card. Run gpu-lab feedback calibrate on the selected device")
    saved = data.get("feedback_identity")
    backend = identity.get("backend", "amd")
    fields = ["pci", "device_key", "arch", "kernel"]
    fields.extend({
        "amd": ["hip"],
        "nvidia": ["cuda", "runtime_key"],
        "intel": ["level_zero", "driver", "runtime_key"],
    }[backend])
    if not isinstance(saved, dict) or saved.get("backend", "amd") != backend or any(
        saved.get(k) != identity[k] for k in fields
    ):
        raise ValueError("missing or stale calibration identity. Recalibrate with gpu-lab feedback calibrate")

    # Compare after the runtime probe, when the selected card has woken up. A change in
    # negotiated width or speed can invalidate a previously measured transfer rate.
    def layout(links):
        return [(d["pci"], d["max_width"], d["max_speed"], d["width"], d["speed"]) for d in links]

    if layout(identity["links"]) != layout(saved["links"]):
        raise ValueError("the PCI topology has changed. Recalibrate this card")
    verify_scope(data, addresses)
    return file_record(machine)
