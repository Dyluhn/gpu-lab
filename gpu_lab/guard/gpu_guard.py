#!/usr/bin/env python3
"""gpu-guard: Active monitoring, safety enforcement, and alert handling for GPU jobs.

Ported and generalized from diagnosis tools (kcheck.sh, watchdog.sh) to protect
workstation stability during GPU execution without risking unrelated host processes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Callable, Sequence

# Kernel-reported driver faults, timeouts and hardware resets.
DEFAULT_KERNEL_FAULT_REGEX = re.compile(
    r"amdgpu.*(MES|SMU|ring .* timeout|GPU reset|device lost|lost from bus)"
    r"|NVRM:.*(?:\bXid\b|fallen off the bus)"
    r"|\b(?:xe|i915)\b.*(?:GPU HANG|GPU reset|GT reset|engine.*timed out|device wedged)",
    re.IGNORECASE,
)


# Ordinary power-management progress when an idle card wakes. Match only
# the complete known messages so a fault mentioning one of them still trips.
_RESUME_PROGRESS = re.compile(
    r"\bamdgpu [0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]: "
    r"(?:SMU is resuming\.\.\.|SMU is resumed successfully!|program CP_MES_CNTL : 0x[0-9a-fA-F]+)$"
)


def parse_size_bytes(val: str | int) -> int:
    """Parse size string like '15GB', '15000MB', '16GiB', or raw int into bytes."""
    if isinstance(val, int):
        return val
    s = str(val).strip()
    units = {
        "b": 1,
        "k": 1024,
        "kb": 1000,
        "kib": 1024,
        "m": 1024**2,
        "mb": 1000**2,
        "mib": 1024**2,
        "g": 1024**3,
        "gb": 1000**3,
        "gib": 1024**3,
        "t": 1024**4,
        "tb": 1000**4,
        "tib": 1024**4,
    }
    match = re.match(r"^(\d+(?:\.\d+)?)\s*([a-zA-Z]*)$", s)
    if not match:
        raise ValueError(f"Cannot parse size string: {val}")
    num_str, unit_str = match.groups()
    num = float(num_str)
    unit = unit_str.lower()
    mult = units.get(unit, 1)
    return int(num * mult)


def parse_iso_or_short(ts_str: str) -> datetime | None:
    """Parse an ISO timestamp or syslog short-iso timestamp string."""
    ts_str = ts_str.strip()
    try:
        # Match standard ISO format e.g. 2026-09-30T14:04:00-05:00 or 2026-09-30T14:04:00
        return datetime.fromisoformat(ts_str)
    except Exception:
        pass
    for fmt in (
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            return datetime.strptime(ts_str, fmt)
        except ValueError:
            pass
    return None


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    start_time: str
    cmdline: str = ""


class ProcessTracker:
    """Tracks processes and guards against killing dead or reused PIDs."""

    def __init__(
        self,
        proc_root: Path = Path("/proc"),
        killer: Callable[[int, int], None] = os.kill,
    ):
        self.proc_root = Path(proc_root)
        self.killer = killer

    def inspect_process(self, pid: int) -> ProcessIdentity | None:
        """Inspect /proc/<pid>/stat and /proc/<pid>/cmdline to capture identity."""
        stat_file = self.proc_root / str(pid) / "stat"
        cmdline_file = self.proc_root / str(pid) / "cmdline"
        if not stat_file.is_file():
            return None
        try:
            content = stat_file.read_text(encoding="utf-8", errors="replace")
            # /proc/[pid]/stat format: pid (comm) state ppid pgrp session tty_nr tpgid flags
            # minflt cminflt majflt cmajflt utime stime cutime cstime priority nice
            # num_threads itrealvalue starttime (field 22, 1-indexed)
            # Find the closing parenthesis for 'comm' to safely parse remaining fields
            rparen = content.rfind(")")
            if rparen == -1:
                return None
            rest = content[rparen + 2 :].split()
            # starttime is field index 19 in the split array (which corresponds to field 22 overall)
            start_time = rest[19] if len(rest) > 19 else ""
            cmdline = ""
            if cmdline_file.is_file():
                cmdline = cmdline_file.read_text(
                    encoding="utf-8", errors="replace"
                ).replace("\x00", " ")
            return ProcessIdentity(
                pid=pid, start_time=start_time, cmdline=cmdline.strip()
            )
        except Exception:
            return None

    def is_identity_valid(self, identity: ProcessIdentity) -> bool:
        """Verify the PID is still alive and belongs to the exact same original process."""
        current = self.inspect_process(identity.pid)
        if current is None:
            return False
        # If start_time was captured, verify it matches
        if identity.start_time and current.start_time != identity.start_time:
            return False
        return True

    def stop_identity(self, identity: ProcessIdentity, timeout: float = 2.0) -> bool:
        """Safely terminate a tracked process if its identity matches."""
        if not self.is_identity_valid(identity):
            return False
        pid = identity.pid
        try:
            self.killer(pid, signal.SIGTERM)
        except ProcessLookupError:
            return True
        except Exception as e:
            sys.stderr.write(f"Error sending SIGTERM to pid {pid}: {e}\n")

        # Wait briefly up to timeout
        step = 0.05
        elapsed = 0.0
        while elapsed < timeout:
            if not self.is_identity_valid(identity):
                return True
            time.sleep(step)
            elapsed += step

        # Force kill if still valid
        if self.is_identity_valid(identity):
            try:
                self.killer(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception as e:
                sys.stderr.write(f"Error sending SIGKILL to pid {pid}: {e}\n")
        return True


class KernelMonitor:
    """Monitors kernel dmesg / journalctl for GPU fault messages."""

    def __init__(
        self,
        fault_regex: re.Pattern = DEFAULT_KERNEL_FAULT_REGEX,
        journal_cmd: Sequence[str] | None = None,
        custom_reader: Callable[[str], str] | None = None,
    ):
        self.fault_regex = fault_regex
        self.journal_cmd = journal_cmd
        self.custom_reader = custom_reader

    def get_kernel_output(self, since_str: str) -> str:
        """Fetch kernel messages since since_str."""
        if self.custom_reader:
            return self.custom_reader(since_str)
        cmd = self.journal_cmd or [
            "journalctl",
            "-k",
            "--since",
            since_str,
            "-o",
            "short-iso",
        ]
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            return res.stdout
        except Exception as e:
            sys.stderr.write(f"Failed to read kernel messages via journalctl: {e}\n")
            return ""

    def check_faults(
        self, since_str: str, since_dt: datetime | None = None
    ) -> list[str]:
        """Check for kernel faults matching the fault regex occurring after since_dt."""
        raw = self.get_kernel_output(since_str)
        fault_lines: list[str] = []
        for line in raw.splitlines():
            line_str = line.strip()
            if not line_str:
                continue
            if (self.fault_regex is DEFAULT_KERNEL_FAULT_REGEX and line_str.lower().count("amdgpu") == 1
                    and _RESUME_PROGRESS.search(line_str)):
                continue
            if self.fault_regex.search(line_str):
                # If since_dt is provided, extract timestamp from beginning of line if present
                if since_dt:
                    parts = line_str.split(maxsplit=1)
                    if parts:
                        line_dt = parse_iso_or_short(parts[0])
                        if line_dt:
                            # Normalize timezones for comparison
                            dt1 = (
                                since_dt
                                if since_dt.tzinfo
                                else since_dt.replace(tzinfo=timezone.utc)
                            )
                            dt2 = (
                                line_dt
                                if line_dt.tzinfo
                                else line_dt.replace(tzinfo=timezone.utc)
                            )
                            # Truncate dt1 to seconds minus 1s margin for second-resolution logs
                            dt1_threshold = dt1.replace(microsecond=0) - timedelta(seconds=1)
                            if dt2 < dt1_threshold:
                                # Fault line occurred before the job start time, ignore
                                continue
                fault_lines.append(line_str)
        return fault_lines


class VramMonitor:
    """Monitors sysfs VRAM usage nodes for GPU cards."""

    def __init__(
        self,
        sysfs_root: Path = Path("/sys/class/drm"),
        custom_reader: Callable[[str], int] | None = None,
    ):
        self.sysfs_root = Path(sysfs_root)
        self.custom_reader = custom_reader

    def get_vram_used(self, card_id: str) -> int:
        """Get used VRAM in bytes for a card (e.g. 'card0' or 'card1')."""
        if self.custom_reader:
            return self.custom_reader(card_id)
        card_dir = card_id if card_id.startswith("card") else f"card{card_id}"
        path = self.sysfs_root / card_dir / "device" / "mem_info_vram_used"
        if not path.is_file():
            # Try alternate path
            path = self.sysfs_root / card_dir / "mem_info_vram_used"
        return int(path.read_text(encoding="utf-8").strip())

    def check_limits(self, limits: dict[str, int]) -> list[str]:
        """Check all configured limits. Returns breach description strings."""
        breaches: list[str] = []
        for card_id, limit_bytes in limits.items():
            try:
                used = self.get_vram_used(card_id)
                if type(used) is not int or used < 0:
                    raise ValueError("invalid memory reading")
            except (ValueError, OSError) as exc:
                breaches.append(f"VRAM monitor failed on {card_id}: {exc}")
                continue
            if used > limit_bytes:
                breaches.append(
                    f"VRAM limit breached on {card_id}: {used} bytes used > {limit_bytes} bytes limit"
                )
        return breaches


class GpuGuard:
    """Orchestrates job protection, watchdog monitoring, and emergency response."""

    def __init__(
        self,
        job_name: str = "gpu-job",
        owned_pids: Sequence[int] | None = None,
        owned_containers: Sequence[str] | None = None,
        vram_limits: dict[str, int] | None = None,
        display_card: str | None = None,
        since_str: str | None = None,
        alert_file: Path | str = "GPU-ALERT",
        log_dir: Path | str = ".",
        gate_file: Path | str | None = None,
        proc_tracker: ProcessTracker | None = None,
        kernel_monitor: KernelMonitor | None = None,
        vram_monitor: VramMonitor | None = None,
        container_runner: Callable[[list[str]], subprocess.CompletedProcess] | None = None,
    ):
        self.job_name = job_name
        self.vram_limits = dict(vram_limits) if vram_limits else {}
        self.display_card = display_card
        self.alert_file = Path(alert_file)
        self.log_dir = Path(log_dir)
        self.gate_file = Path(gate_file) if gate_file else None

        self.proc_tracker = proc_tracker or ProcessTracker()
        self.kernel_monitor = kernel_monitor or KernelMonitor()
        self.vram_monitor = vram_monitor or VramMonitor()
        self.container_runner = container_runner or (
            lambda cmd: subprocess.run(cmd, capture_output=True, text=True, check=False)
        )

        now = datetime.now().astimezone()
        self.start_dt = now
        self.since_str = since_str or now.isoformat(timespec="seconds")

        # Track owned process identities
        self.tracked_identities: list[ProcessIdentity] = []
        if owned_pids:
            for pid in owned_pids:
                ident = self.proc_tracker.inspect_process(pid)
                if ident:
                    self.tracked_identities.append(ident)
                else:
                    # Stored identity with empty start_time if process not yet spawned or simulated
                    self.tracked_identities.append(ProcessIdentity(pid=pid, start_time=""))

        self.owned_containers: list[str] = list(owned_containers) if owned_containers else []

    def register_pid(self, pid: int) -> None:
        """Register a newly spawned owned PID."""
        ident = self.proc_tracker.inspect_process(pid)
        if ident:
            self.tracked_identities.append(ident)
        else:
            self.tracked_identities.append(ProcessIdentity(pid=pid, start_time=""))

    def check_status(self) -> tuple[bool, str, list[str]]:
        """Check kernel messages and VRAM limits.
        
        Returns (has_alert, alert_type, list_of_evidence_lines).
        """
        # 1. Check kernel faults
        faults = self.kernel_monitor.check_faults(
            since_str=self.since_str, since_dt=self.start_dt
        )
        if faults:
            return True, "KERNEL_FAULT", faults

        # 2. Check VRAM breaches
        breaches = self.vram_monitor.check_limits(self.vram_limits)
        if breaches:
            return True, "VRAM_BREACH", breaches

        return False, "", []

    def trigger_emergency_stop(self, alert_type: str, evidence: list[str]) -> None:
        """Execute emergency mitigation: stop owned jobs only, save logs, write ALERT."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        now_str = datetime.now().astimezone().isoformat()

        # 1. Stop only owned process identities
        for ident in self.tracked_identities:
            self.proc_tracker.stop_identity(ident)

        # 2. Stop only owned containers
        for c in self.owned_containers:
            try:
                # Docker stop
                self.container_runner(["docker", "stop", "-t", "10", c])
                # Docker logs
                logs_res = self.container_runner(["docker", "logs", c])
                (self.log_dir / f"alert-{c}.log").write_text(
                    logs_res.stdout + logs_res.stderr, encoding="utf-8"
                )
                # Docker rm
                self.container_runner(["docker", "rm", "-f", c])
            except Exception as e:
                sys.stderr.write(f"Error cleaning container {c}: {e}\n")

        # 3. Save kernel snapshot
        kernel_log = self.kernel_monitor.get_kernel_output(self.since_str)
        (self.log_dir / "alert-kernel.log").write_text(kernel_log, encoding="utf-8")

        # 4. Write ALERT file
        alert_content = [
            f"GPU ALERT at {now_str} (since {self.since_str})",
            f"Job Name: {self.job_name}",
            f"Alert Type: {alert_type}",
            "Evidence:",
            *evidence,
            "",
        ]
        self.alert_file.parent.mkdir(parents=True, exist_ok=True)
        self.alert_file.write_text("\n".join(alert_content), encoding="utf-8")

        # 5. Remove gate file if present
        if self.gate_file and self.gate_file.is_file():
            try:
                self.gate_file.unlink()
            except Exception:
                pass

    def run_command(self, cmd: Sequence[str], poll_interval: float = 0.5) -> int:
        """Run a command under gpu-guard protection."""
        proc = subprocess.Popen(cmd)
        self.register_pid(proc.pid)

        while True:
            # Check if process exited
            ret = proc.poll()
            if ret is not None:
                # One final safety check
                has_alert, alert_type, evidence = self.check_status()
                if has_alert:
                    self.trigger_emergency_stop(alert_type, evidence)
                    return 1
                return ret

            # Check safety conditions
            has_alert, alert_type, evidence = self.check_status()
            if has_alert:
                self.trigger_emergency_stop(alert_type, evidence)
                return 1

            # Wake promptly for short probes, still perform the final safety check above.
            try:
                proc.wait(timeout=poll_interval)
            except subprocess.TimeoutExpired:
                pass

    def watch_loop(self, poll_interval: float = 5.0, once: bool = False) -> int:
        """Run a watchdog loop checking safety periodically."""
        while True:
            has_alert, alert_type, evidence = self.check_status()
            if has_alert:
                self.trigger_emergency_stop(alert_type, evidence)
                return 1

            if once:
                return 0

            time.sleep(poll_interval)


def parse_vram_limit_args(vram_args: list[str] | None) -> dict[str, int]:
    """Parse args like ['card0=15GB', 'card1=14000MB']."""
    limits = {}
    if not vram_args:
        return limits
    for item in vram_args:
        for part in item.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(f"Invalid vram limit format: '{part}'. Expected card=limit")
            card, lim = part.split("=", 1)
            limits[card.strip()] = parse_size_bytes(lim.strip())
    return limits


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gpu-lab guard", description="gpu-guard: GPU safety runner and watchdog")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # Common options
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--job-name", default="gpu-job", help="Identifier for current job")
    common.add_argument("--vram-limit", action="append", help="Per-card limit e.g. card0=15GB")
    common.add_argument("--backend", choices=("amd", "nvidia", "intel"), default="amd",
                        help="NVIDIA and Intel use one physical PCI address as the VRAM limit key")
    common.add_argument("--display-card", help="Display card identifier (e.g. card0)")
    common.add_argument("--since", help="Start timestamp for kernel check")
    common.add_argument("--alert-file", default="GPU-ALERT", help="Path to ALERT output file")
    common.add_argument("--log-dir", default=".", help="Directory to save alert logs")
    common.add_argument("--gate-file", help="Gate file to remove on alert (e.g. GPU-MEASURING)")
    common.add_argument("--sysfs-root", default="/sys/class/drm", help="DRM sysfs root directory")

    # Subcommand: run
    parser_run = subparsers.add_parser("run", parents=[common], help="Run a command under gpu-guard")
    parser_run.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to run (precede with --)")

    # Subcommand: watch
    parser_watch = subparsers.add_parser("watch", parents=[common], help="Run standalone watchdog loop")
    parser_watch.add_argument("--pids", help="Comma-separated PIDs owned by the job")
    parser_watch.add_argument("--containers", help="Comma-separated container names owned by the job")
    parser_watch.add_argument("--interval", type=float, default=5.0, help="Poll interval in seconds")
    parser_watch.add_argument("--once", action="store_true", help="Perform a single inspection and exit")

    args = parser.parse_args(argv)

    vram_limits = parse_vram_limit_args(args.vram_limit)
    vram_mon = VramMonitor(sysfs_root=Path(args.sysfs_root))
    if args.backend != "amd":
        from gpu_lab.hardware.telemetry import monitor

        if len(vram_limits) != 1 or not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", next(iter(vram_limits))):
            raise ValueError(f"{args.backend} requires one --vram-limit PCI=BYTES")
        pci = next(iter(vram_limits))
        with monitor(args.backend, pci) as reader:
            vram_mon = VramMonitor(custom_reader=lambda _key: reader.memory()["used_bytes"])
            failures = vram_mon.check_limits(vram_limits)
            if failures:
                raise ValueError(failures[0])
            return supervise(args, vram_limits, vram_mon)
    return supervise(args, vram_limits, vram_mon)


def supervise(args, vram_limits, vram_mon):
    if args.subcommand == "run":
        cmd = args.cmd
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            sys.stderr.write("gpu-guard run: no command specified after --\n")
            return 2

        guard = GpuGuard(
            job_name=args.job_name,
            vram_limits=vram_limits,
            display_card=args.display_card,
            since_str=args.since,
            alert_file=args.alert_file,
            log_dir=args.log_dir,
            gate_file=args.gate_file,
            vram_monitor=vram_mon,
        )
        return guard.run_command(cmd)

    elif args.subcommand == "watch":
        pids = [int(p.strip()) for p in args.pids.split(",") if p.strip()] if args.pids else []
        containers = [c.strip() for c in args.containers.split(",") if c.strip()] if args.containers else []

        guard = GpuGuard(
            job_name=args.job_name,
            owned_pids=pids,
            owned_containers=containers,
            vram_limits=vram_limits,
            display_card=args.display_card,
            since_str=args.since,
            alert_file=args.alert_file,
            log_dir=args.log_dir,
            gate_file=args.gate_file,
            vram_monitor=vram_mon,
        )
        return guard.watch_loop(poll_interval=args.interval, once=args.once)

    return 0


if __name__ == "__main__":
    sys.exit(main())
