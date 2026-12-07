#!/usr/bin/env bash
# PreToolUse(Bash) hook: GPU Gate safety guard
# Intercepts Bash commands in Claude to prevent GPU execution when an ALERT exists,
# and protects the primary display card from inadvertent lockups.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GPU_LAB_VENV="${GPU_LAB_VENV:-${SCRIPT_DIR}/../.venv}"
exec "${GPU_LAB_PYTHON:-python3}" "$SCRIPT_DIR/gpu_gate_hook.py"
