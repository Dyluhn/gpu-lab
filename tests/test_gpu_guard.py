"""Unit tests for gpu-guard safety monitor and watchdog."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import pytest

from gpu_lab.guard.gpu_guard import (
    GpuGuard,
    KernelMonitor,
    ProcessIdentity,
    ProcessTracker,
    VramMonitor,
    parse_size_bytes,
)


def test_parse_size_bytes():
    assert parse_size_bytes(1024) == 1024
    assert parse_size_bytes("1024") == 1024
    assert parse_size_bytes("1KB") == 1000
    assert parse_size_bytes("1KiB") == 1024
    assert parse_size_bytes("16GB") == 16 * 1000**3
    assert parse_size_bytes("16GiB") == 16 * 1024**3
    assert parse_size_bytes("500MB") == 500 * 1000**2
    assert parse_size_bytes("500MiB") == 500 * 1024**2


@pytest.mark.parametrize("progress", [
    "SMU is resuming...", "SMU is resumed successfully!", "program CP_MES_CNTL : 0x0000000f"
])
def test_wake_progress_is_not_a_fault(progress):
    line = "kernel: amdgpu 0000:ff:00.0: " + progress
    faults = [line + " timeout", "amdgpu GPU reset. " + line, "amdgpu SMU refused to resume"]
    monitor = KernelMonitor(custom_reader=lambda since: "\n".join([line, *faults]))
    assert monitor.check_faults("now") == faults


def test_old_messages_ignored():
    """Kernel faults occurring before the job start time must be ignored."""
    job_start = datetime(2026, 9, 30, 15, 0, 0, tzinfo=timezone.utc)
    old_time = job_start - timedelta(minutes=15)
    recent_time = job_start + timedelta(minutes=2)

    fake_kernel_log = f"""
{old_time.isoformat()} kernel: amdgpu 0000:ff:00.0: [drm] MES ring 0 timeout
{job_start.isoformat()} kernel: normal startup message
{recent_time.isoformat()} kernel: normal execution message
"""
    monitor = KernelMonitor(custom_reader=lambda since: fake_kernel_log)
    faults = monitor.check_faults(since_str="15:00:00", since_dt=job_start)
    assert len(faults) == 0, f"Old fault should have been ignored, but got: {faults}"


def test_each_event_detected():
    """Every documented fault pattern must be detected after job start."""
    job_start = datetime(2026, 9, 30, 15, 0, 0, tzinfo=timezone.utc)
    now_ts = (job_start + timedelta(seconds=10)).isoformat()

    patterns = [
        f"{now_ts} kernel: amdgpu 0000:ff:00.0: [drm] MES ring 0 timeout",
        f"{now_ts} kernel: amdgpu 0000:ff:00.0: SMU failed to respond to message",
        f"{now_ts} kernel: [drm:amdgpu_job_timedout] *ERROR* ring gfx timeout",
        f"{now_ts} kernel: amdgpu 0000:ff:00.0: GPU reset begin!",
        f"{now_ts} kernel: amdgpu 0000:ff:00.0: device lost from bus",
    ]

    for line in patterns:
        monitor = KernelMonitor(custom_reader=lambda since, l=line: l)
        faults = monitor.check_faults(since_str="15:00:00", since_dt=job_start)
        assert len(faults) == 1, f"Pattern failed to match: {line}"
        assert faults[0] == line


def test_vram_breach_detected():
    """VRAM usage exceeding per-card limit triggers an alert."""
    fake_usage = {"card0": 12 * 1024**3, "card1": 15 * 1024**3}
    limits = {"card0": 14 * 1024**3, "card1": 14 * 1024**3}

    vram_mon = VramMonitor(custom_reader=lambda c: fake_usage.get(c, 0))
    breaches = vram_mon.check_limits(limits)
    assert len(breaches) == 1
    assert "card1" in breaches[0]
    assert "15" in breaches[0] or "bytes used" in breaches[0]


@pytest.mark.slow
def test_unrelated_jobs_untouched():
    """Emergency stop targets only registered owned PIDs; unrelated jobs are untouched."""
    killed_pids = []

    def mock_killer(pid, sig):
        killed_pids.append((pid, sig))

    tracker = ProcessTracker(killer=mock_killer)
    # Mock identity valid
    tracker.is_identity_valid = lambda ident: True

    # Owned PID 101, Unrelated PID 999
    owned = [ProcessIdentity(pid=101, start_time="1000")]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        guard = GpuGuard(
            job_name="test-isolated",
            owned_pids=[101],
            proc_tracker=tracker,
            alert_file=tmp_path / "ALERT",
            log_dir=tmp_path / "logs",
        )
        guard.tracked_identities = owned

        # Trigger emergency stop
        guard.trigger_emergency_stop("TEST_ALERT", ["Simulated fault"])

        # Check killed PIDs
        killed_pid_set = {p for p, _ in killed_pids}
        assert 101 in killed_pid_set
        assert 999 not in killed_pid_set, "Unrelated PID 999 was touched!"


def test_stale_or_reused_pid_protection():
    """If a tracked PID died and its PID was reused, it must NOT be killed."""
    killed_pids = []

    def mock_killer(pid, sig):
        killed_pids.append((pid, sig))

    with tempfile.TemporaryDirectory() as tmp_proc:
        proc_path = Path(tmp_proc)
        tracker = ProcessTracker(proc_root=proc_path, killer=mock_killer)

        # 1. Setup simulated process 501 with starttime 11111
        p501_stat = proc_path / "501" / "stat"
        p501_stat.parent.mkdir(parents=True)
        # 22 fields minimum. starttime is field 22.
        p501_stat.write_text(
            "501 (myproc) S 1 501 501 0 -1 4194304 100 0 0 0 10 20 0 0 20 0 1 0 11111 20000\n"
        )

        identity = tracker.inspect_process(501)
        assert identity is not None
        assert identity.start_time == "11111"
        assert tracker.is_identity_valid(identity) is True

        # 2. Case A: Process died (stat file disappears)
        p501_stat.unlink()
        assert tracker.is_identity_valid(identity) is False
        stopped = tracker.stop_identity(identity)
        assert len(killed_pids) == 0, "Dead PID should not receive signals"

        # 3. Case B: PID was reused by another process with starttime 22222
        p501_stat.write_text(
            "501 (otherproc) S 1 501 501 0 -1 4194304 100 0 0 0 10 20 0 0 20 0 1 0 22222 20000\n"
        )
        assert tracker.is_identity_valid(identity) is False
        stopped = tracker.stop_identity(identity)
        assert len(killed_pids) == 0, "Reused PID must not be killed!"


@pytest.mark.slow
def test_gpu_guard_clean_run():
    """Clean execution without fault returns command exit code and generates no alerts."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        alert_file = tmp_path / "GPU-ALERT"
        guard = GpuGuard(
            job_name="clean-job",
            alert_file=alert_file,
            log_dir=tmp_path / "logs",
            kernel_monitor=KernelMonitor(custom_reader=lambda since: ""),
            vram_monitor=VramMonitor(custom_reader=lambda card: 1024),
        )
        ret = guard.run_command(["echo", "all good"])
        assert ret == 0
        assert not alert_file.exists()


def test_gpu_guard_watch_mode_alert():
    """Watch mode triggers alert file and non-zero exit code when fault occurs."""
    now_ts = datetime.now(timezone.utc).isoformat()
    fault_log = f"{now_ts} kernel: amdgpu 0000:ff:00.0: [drm] MES ring 0 timeout\n"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        alert_file = tmp_path / "GPU-ALERT"
        log_dir = tmp_path / "logs"

        guard = GpuGuard(
            job_name="watch-alert-test",
            alert_file=alert_file,
            log_dir=log_dir,
            kernel_monitor=KernelMonitor(custom_reader=lambda since: fault_log),
            vram_monitor=VramMonitor(custom_reader=lambda card: 1024),
        )
        ret = guard.watch_loop(once=True)
        assert ret == 1
        assert alert_file.exists()
        alert_text = alert_file.read_text()
        assert "KERNEL_FAULT" in alert_text
        assert "MES ring 0 timeout" in alert_text
        assert (log_dir / "alert-kernel.log").exists()
