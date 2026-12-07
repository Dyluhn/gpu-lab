"""Unit tests for Claude PreToolUse GPU Safety Gate hook."""

from pathlib import Path
import tempfile
import pytest

from claude.gpu_gate_hook import (
    analyze_command,
    evaluate_hook,
    unwrap_command_tokens,
)


@pytest.fixture(autouse=True)
def machine_config(tmp_path, monkeypatch):
    import json
    config = tmp_path / "machine.json"
    config.write_text(json.dumps({"display_card": {"pci": "0000:ff:00.0", "render_node": "renderD999", "index": 2}}))
    monkeypatch.setenv("GPU_LAB_MACHINE", str(config))
    monkeypatch.delenv("GPU_ALLOW_DISPLAY", raising=False)
    return config


def test_command_unwrapping():
    """Unwrap systemd-run, nice, bash -c, and extract environment prefixes."""
    tokens = ["systemd-run", "--user", "--scope", "--", "nice", "-n", "19", "HIP_VISIBLE_DEVICES=1", "python3", "eval.py"]
    eff, envs = unwrap_command_tokens(tokens)
    assert eff == ["python3", "eval.py"]
    assert envs == {"HIP_VISIBLE_DEVICES": "1"}

    # Nested bash -c
    tokens2 = ["bash", "-c", "GPU_ALLOW_DISPLAY=1 HIP_VISIBLE_DEVICES=2 python3 run.py"]
    eff2, envs2 = unwrap_command_tokens(tokens2)
    assert eff2 == ["python3", "run.py"]
    assert envs2["GPU_ALLOW_DISPLAY"] == "1"
    assert envs2["HIP_VISIBLE_DEVICES"] == "2"


def test_harmless_cpu_commands_allowed():
    """Harmless text mentions and CPU tasks must be allowed without obstruction."""
    harmless_cmds = [
        'git commit -m "fix amdgpu GPU reset kernel bug"',
        'grep -r "CUDA_VISIBLE_DEVICES" src/',
        'echo "HIP_VISIBLE_DEVICES=2 python launch"',
        'pytest tests/test_gpu_guard.py -v',
        'cat /sys/class/drm/card0/device/mem_info_vram_used',
        'ls -la /dev/dri',
        'diff old.py new.py',
    ]

    for cmd in harmless_cmds:
        analysis = analyze_command(cmd)
        assert analysis["is_gpu_command"] is False, f"Command was falsely marked as GPU command: {cmd}"

        decision, reason = evaluate_hook({"tool_name": "Bash", "tool_input": {"command": cmd}})
        assert decision == "allow"
        assert reason is None


def test_display_card_without_override_denied():
    """Commands targeting the display card (configured device) without override are denied."""
    display_cmds = [
        "HIP_VISIBLE_DEVICES=2 python -m exl3_moe.benchmark",
        "CUDA_VISIBLE_DEVICES=2,1 python -m exl3_moe.benchmark",
        "docker run --device=/dev/dri/renderD999 my-image",
        "systemd-run -- nice -n 19 HIP_VISIBLE_DEVICES=2 python3 tcc_recipe.py",
    ]

    for cmd in display_cmds:
        decision, reason = evaluate_hook(
            {"tool_name": "Bash", "tool_input": {"command": cmd}},
            custom_alert_file="/nonexistent/ALERT",
        )
        assert decision == "deny", f"Command targeting display should have been denied: {cmd}"
        assert "targets display card" in reason


def test_display_card_with_override_allowed():
    """Passing GPU_ALLOW_DISPLAY=1 allows display card targeting when no alert is active."""
    cmd = "GPU_ALLOW_DISPLAY=1 HIP_VISIBLE_DEVICES=2 python -m exl3_moe.benchmark"
    decision, reason = evaluate_hook(
        {"tool_name": "Bash", "tool_input": {"command": cmd}},
        custom_alert_file="/nonexistent/ALERT",
    )
    assert decision == "allow"
    assert reason is None


def test_override_cannot_bypass_active_alert():
    """An active ALERT file blocks GPU commands even if GPU_ALLOW_DISPLAY=1 is present."""
    with tempfile.NamedTemporaryFile() as tmp_alert:
        tmp_alert.write(b"Active kernel fault\n")
        tmp_alert.flush()

        # Both with and without override must be DENIED
        cmds = [
            "HIP_VISIBLE_DEVICES=1 python -m exl3_moe.benchmark",
            "GPU_ALLOW_DISPLAY=1 HIP_VISIBLE_DEVICES=2 python -m exl3_moe.benchmark",
            "docker run --device=/dev/kfd my-image",
        ]

        for cmd in cmds:
            decision, reason = evaluate_hook(
                {"tool_name": "Bash", "tool_input": {"command": cmd}},
                custom_alert_file=tmp_alert.name,
            )
            assert decision == "deny", f"Command should be blocked by active alert: {cmd}"
            assert "Active ALERT file found" in reason


def test_secondary_gpu_allowed_when_clean():
    """Targeting secondary GPU (device 1) is allowed when no alert exists."""
    cmd = "HIP_VISIBLE_DEVICES=1 python -m exl3_moe.benchmark"
    decision, reason = evaluate_hook(
        {"tool_name": "Bash", "tool_input": {"command": cmd}},
        custom_alert_file="/nonexistent/ALERT",
    )
    assert decision == "allow"
    assert reason is None


def test_non_bash_tool_passthrough():
    """Non-Bash tool invocations are always passed through."""
    decision, reason = evaluate_hook(
        {"tool_name": "ViewFile", "tool_input": {"path": "/tmp/example/file.txt"}}
    )
    assert decision == "allow"


def test_missing_display_config_requires_explicit_card(machine_config):
    machine_config.write_text("{}")
    decision, reason = evaluate_hook({"tool_name": "Bash", "tool_input": {"command": "rocminfo"}})
    assert decision == "deny"
    assert "display_card" in reason
    decision, _ = evaluate_hook({"tool_name": "Bash", "tool_input": {"command": "HIP_VISIBLE_DEVICES=1 rocminfo"}})
    assert decision == "allow"


def test_display_pci_from_config_denied():
    decision, reason = evaluate_hook({"tool_name": "Bash", "tool_input": {"command": "ROCR_VISIBLE_DEVICES=0000:ff:00.0 rocminfo"}})
    assert decision == "deny"
    assert "targets display card" in reason
