#!/usr/bin/env python3
"""Claude PreToolUse Hook: GPU Safety Gate.

Inspects tool calls for Bash commands.
- Denies GPU-launching commands when an ALERT file exists.
- Denies GPU commands targeting the primary display card unless GPU_ALLOW_DISPLAY=1.
- Allows normal CPU commands, text searches, git commits, and allowed secondary GPU jobs.
- Never allows GPU_ALLOW_DISPLAY=1 to bypass an active ALERT file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import sys
from typing import Any

# Default alert file locations to check
DEFAULT_ALERT_PATHS = [
    Path("GPU-ALERT"),
    Path("KERNEL-ALERT"),
]

# CPU-safe commands whose text mentions of GPU terms must not trigger denial
CPU_SAFE_COMMANDS = {
    "git",
    "grep",
    "egrep",
    "fgrep",
    "rg",
    "ag",
    "echo",
    "cat",
    "less",
    "more",
    "head",
    "tail",
    "ls",
    "find",
    "diff",
    "sed",
    "awk",
    "wc",
    "stat",
    "file",
    "pytest",
    "unittest",
    "ruff",
    "black",
    "flake8",
    "mypy",
    "python3 -m pytest",
    "python -m pytest",
}

# Wrapper commands that enclose inner commands
WRAPPERS = {
    "systemd-run",
    "nice",
    "nohup",
    "sudo",
    "bash",
    "sh",
    "zsh",
    "gpu-guard",
}


def check_alert_active(custom_alert_file: str | None = None) -> Path | None:
    """Check if any active alert file exists on disk."""
    if custom_alert_file:
        p = Path(custom_alert_file)
        if p.is_file():
            return p
    env_alert = os.environ.get("GPU_ALERT_FILE")
    if env_alert and Path(env_alert).is_file():
        return Path(env_alert)
    for p in DEFAULT_ALERT_PATHS:
        if p.is_file():
            return p
    return None


def unwrap_command_tokens(tokens: list[str]) -> tuple[list[str], dict[str, str]]:
    """Unwrap wrapper prefixes (systemd-run, nice, env, bash -c) and collect env vars."""
    env_vars: dict[str, str] = {}
    i = 0
    while i < len(tokens):
        token = tokens[i]

        # Check for ENV=VALUE prefix
        if "=" in token and not token.startswith("-"):
            k, v = token.split("=", 1)
            env_vars[k] = v
            i += 1
            continue

        # Check for env command
        if token == "env":
            i += 1
            continue

        # Check for nice
        if token == "nice":
            i += 1
            if i < len(tokens) and tokens[i] in ("-n", "--adjustment"):
                i += 2
            continue

        # Check for nohup
        if token == "nohup":
            i += 1
            continue

        # Check for systemd-run
        if token == "systemd-run":
            # Skip until '--'
            while i < len(tokens) and tokens[i] != "--":
                i += 1
            if i < len(tokens) and tokens[i] == "--":
                i += 1
            continue

        # Check for gpu-guard run -- <cmd>
        if token in ("gpu-guard", "./bin/gpu-guard", "bin/gpu-guard"):
            while i < len(tokens) and tokens[i] != "--":
                i += 1
            if i < len(tokens) and tokens[i] == "--":
                i += 1
            continue

        # Check for bash -c / sh -c
        if token in ("bash", "sh", "zsh") and i + 1 < len(tokens) and tokens[i + 1] == "-c":
            i += 2
            if i < len(tokens):
                inner_cmd = tokens[i]
                try:
                    inner_tokens = shlex.split(inner_cmd)
                    sub_tokens, sub_env = unwrap_command_tokens(inner_tokens)
                    env_vars.update(sub_env)
                    return sub_tokens, env_vars
                except Exception:
                    return [tokens[i]], env_vars
            break

        break

    return tokens[i:], env_vars


def display_card_identifiers() -> set[str]:
    """Read PCI/render identifiers (and optional visibility index) from machine config."""
    config_path = Path(os.environ.get("GPU_LAB_MACHINE", "~/.config/gpu-lab/machine.json")).expanduser()
    try:
        card = json.loads(config_path.read_text()).get("display_card")
    except (OSError, ValueError, AttributeError):
        return set()
    if not isinstance(card, dict):
        return set()
    identifiers = {str(value) for value in card.values() if value is not None}
    pci = card.get("pci")
    render_node = card.get("render_node")
    for node in Path("/sys/class/drm").glob("*"):
        if (pci and (node / "device").resolve().name == pci) or node.name == render_node:
            identifiers.add(node.name)
    return identifiers


def analyze_command(command_str: str) -> dict[str, Any]:
    """Analyze a bash command string for GPU usage and target devices."""
    result: dict[str, Any] = {
        "is_gpu_command": False,
        "targets_display": False,
        "device_ids": [],
        "reasons": [],
    }

    display_ids = display_card_identifiers()

    try:
        tokens = shlex.split(command_str)
    except Exception:
        # Fallback to simple split if shlex fails on malformed input
        tokens = command_str.split()

    if not tokens:
        return result

    effective_tokens, env_vars = unwrap_command_tokens(tokens)
    if not effective_tokens:
        return result

    lead_cmd = effective_tokens[0]
    lead_base = os.path.basename(lead_cmd)

    # 1. If lead command is CPU-safe, it's not a GPU launch
    if lead_base in CPU_SAFE_COMMANDS:
        return result

    # 2. Check environment variables
    # e.g. HIP_VISIBLE_DEVICES=0 or CUDA_VISIBLE_DEVICES=0,1
    vis_devs = (
        env_vars.get("HIP_VISIBLE_DEVICES")
        or env_vars.get("CUDA_VISIBLE_DEVICES")
        or env_vars.get("ROCR_VISIBLE_DEVICES")
    )
    if vis_devs is not None:
        result["is_gpu_command"] = True
        result["reasons"].append(f"GPU visibility environment variable set: {vis_devs}")
        devs = [d.strip() for d in vis_devs.split(",") if d.strip()]
        result["device_ids"].extend(devs)
        if display_ids.intersection(devs):
            result["targets_display"] = True

    # 3. Check docker / container device arguments
    if lead_base in ("docker", "podman"):
        cmd_str = " ".join(effective_tokens)
        if re.search(r"--device[= ]/dev/kfd", cmd_str) or re.search(r"--device[= ]/dev/dri", cmd_str):
            result["is_gpu_command"] = True
            result["reasons"].append("Container mapped with GPU device nodes (/dev/kfd, /dev/dri)")
            nodes = re.findall(r"--device[= ](/dev/dri/[^ :]+)", cmd_str)
            result["device_ids"].extend(nodes)
            if any(Path(node).name in display_ids for node in nodes):
                result["targets_display"] = True
        if "--gpus" in effective_tokens:
            result["is_gpu_command"] = True
            result["reasons"].append("Container requested GPU via --gpus")

    # 4. Check direct runtime / server execution
    if lead_base in ("vllm", "rocminfo", "rocm-smi"):
        result["is_gpu_command"] = True
        result["reasons"].append(f"Direct GPU tool invocation: {lead_base}")

    # Check runtime scripts targeting GPU
    if lead_base.startswith("python"):
        cmd_str = " ".join(effective_tokens)
        if "exl3_moe" in cmd_str and ("serve" in cmd_str or "benchmark" in cmd_str or "run" in cmd_str):
            result["is_gpu_command"] = True
            result["reasons"].append("Execution of model runtime")
        if "tcc_recipe.py" in cmd_str:
            result["is_gpu_command"] = True
            result["reasons"].append("Execution of tcc_recipe engine launcher")
        if "vllm.entrypoints" in cmd_str:
            result["is_gpu_command"] = True
            result["reasons"].append("vLLM entrypoint execution")

    # 5. Check if GPU_ALLOW_DISPLAY is explicitly present in environment
    if env_vars.get("GPU_ALLOW_DISPLAY") == "1" or os.environ.get("GPU_ALLOW_DISPLAY") == "1":
        result["allow_display_override"] = True
    else:
        result["allow_display_override"] = False

    return result


def evaluate_hook(input_json: dict[str, Any], custom_alert_file: str | None = None) -> tuple[str, str | None]:
    """Evaluate tool call input.
    
    Returns (decision, reason):
    - ("allow", None)
    - ("deny", reason_string)
    """
    tool_name = input_json.get("tool_name", "")
    if tool_name.lower() != "bash":
        return "allow", None

    tool_input = input_json.get("tool_input", {})
    command = tool_input.get("command", "")
    if not command:
        return "allow", None

    analysis = analyze_command(command)
    if not analysis["is_gpu_command"]:
        return "allow", None

    # Active ALERT file check
    active_alert = check_alert_active(custom_alert_file)
    if active_alert:
        return "deny", (
            f"Active ALERT file found ({active_alert}). "
            "GPU commands are blocked until previous kernel or memory alerts are reviewed and resolved."
        )

    # Display card check
    if not display_card_identifiers() and not analysis["device_ids"]:
        return "deny", "Set display_card in the machine config ($GPU_LAB_MACHINE or ~/.config/gpu-lab/machine.json) before running GPU commands without an explicit card."

    if analysis["targets_display"] and not analysis.get("allow_display_override"):
        return "deny", (
            "GPU command targets display card without GPU_ALLOW_DISPLAY=1 override. "
            "To safeguard desktop display stability, specify a non-display GPU "
            "or explicitly pass GPU_ALLOW_DISPLAY=1."
        )

    return "allow", None


def main() -> int:
    try:
        raw = sys.stdin.read()
        if not raw.strip():
            print(json.dumps({}))
            return 0
        data = json.loads(raw)
    except Exception:
        # Fail-open on non-JSON input per Claude hook safety conventions
        print(json.dumps({}))
        return 0

    decision, reason = evaluate_hook(data)
    if decision == "deny":
        resp = {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }
        }
        print(json.dumps(resp))
        return 0

    # Allowed
    print(json.dumps({}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
