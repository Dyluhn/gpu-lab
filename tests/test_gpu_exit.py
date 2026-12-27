"""gpu-safe-exit's process teardown, on ordinary CPU child processes (no GPU)."""
import subprocess
import sys
from pathlib import Path

from gpu_lab.safety import gpu_exit, rdna4_exit

ROOT = Path(__file__).resolve().parents[1]


def child(code: str) -> subprocess.Popen:
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "ready"
    return proc


def test_sigterm_is_enough_for_a_cooperative_process():
    proc = child("import time; print('ready', flush=True); time.sleep(30)")
    assert gpu_exit.terminate(proc.pid, timeout=5, settle=0) == "terminated"
    assert proc.wait(timeout=5) != 0


def test_process_ignoring_sigterm_is_killed_after_the_grace_period():
    proc = child("import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                 "print('ready', flush=True); time.sleep(30)")
    assert gpu_exit.terminate(proc.pid, timeout=0.3, settle=0) == "killed"
    assert proc.wait(timeout=5) == -9


def test_dry_run_sends_no_signal():
    proc = child("import time; print('ready', flush=True); time.sleep(30)")
    try:
        assert gpu_exit.terminate(proc.pid, dry_run=True) == "dry-run"
        assert proc.poll() is None
    finally:
        proc.kill()
        proc.wait()


def test_absent_pid_exits_nonzero(capsys):
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    assert gpu_exit.main(["--pid", str(proc.pid)]) == 1
    assert "does not exist" in capsys.readouterr().out


def test_rdna4_names_are_compatible_aliases():
    assert rdna4_exit.rdna4_safe_exit is gpu_exit.gpu_safe_exit
    assert rdna4_exit.rdna4_warmup_matmul is gpu_exit.gpu_warmup_matmul


def test_both_wrappers_print_help():
    for name in ("gpu-safe-exit", "rdna4-exit"):
        out = subprocess.run([str(ROOT / "bin" / name), "--help"], capture_output=True, text=True, check=True).stdout
        assert "--pid" in out and "--dry-run" in out
