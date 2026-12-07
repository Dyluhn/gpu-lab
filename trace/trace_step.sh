#!/usr/bin/env bash
# Capture an explicit command through gpu-guard, analyze existing traces, or build the counter probe.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLKIT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
GPU_GUARD="${GPU_GUARD:-${TOOLKIT_DIR}/bin/gpu-guard}"
export PYTHONPATH="${TOOLKIT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
MODE="${1:-}"
[[ $# -gt 0 ]] && shift
case "$MODE" in
    analyze)
        exec "${GPU_LAB_PYTHON:-python3}" -m trace.analyzer "$@" ;;
    capture)
        OUT_DIR=""
        LIVE=0
        while [[ $# -gt 0 ]]; do
            case "$1" in
                --out-dir) OUT_DIR="${2:?--out-dir requires a value}"; shift 2 ;;
                --live) LIVE=1; shift ;;
                --dry-run) LIVE=0; shift ;;
                --) shift; break ;;
                *) echo "Unknown capture option: $1" >&2; exit 2 ;;
            esac
        done
        [[ -n "$OUT_DIR" ]] || { echo "capture requires --out-dir" >&2; exit 2; }
        [[ $# -gt 0 ]] || { echo "capture requires a target command after --" >&2; exit 2; }
        CMD=("$GPU_GUARD" run -- rocprofv3 --kernel-trace --memory-copy-trace --output-format csv,json -d "$OUT_DIR" -- "$@")
        if [[ "$LIVE" == 1 ]]; then exec "${CMD[@]}"; fi
        printf 'Dry run: '; printf '%q ' "${CMD[@]}"; printf '\n' ;;
    probe)
        # Build trace/counter_probe.hip for one card's ISA (never hardcoded) and print the counter check.
        OUT_DIR=""; ARCH=""; PCI=""
        while [[ $# -gt 0 ]]; do
            case "$1" in
                --out-dir) OUT_DIR="${2:?--out-dir requires a value}"; shift 2 ;;
                --arch) ARCH="${2:?--arch requires a value}"; shift 2 ;;
                --pci) PCI="${2:?--pci requires a value}"; shift 2 ;;
                *) echo "Unknown probe option: $1" >&2; exit 2 ;;
            esac
        done
        [[ -n "$OUT_DIR" ]] || { echo "probe requires --out-dir" >&2; exit 2; }
        PY="${GPU_LAB_PYTHON:-python3}"
        if [[ -z "$ARCH" ]]; then
            [[ -n "$PCI" ]] || { echo "probe requires --arch gfxNNNN or --pci DDDD:BB:SS.F" >&2; exit 2; }
            ARCH="$("$PY" -c 'import sys; from calibrate.run import detect_arch; print(detect_arch(sys.argv[1]))' "$PCI")"
        fi
        [[ "$ARCH" =~ ^gfx1[12][0-9a-f]{2}$ ]] || { echo "--arch $ARCH: expected an RDNA 3/4 ISA (gfx11xx, gfx12xx)" >&2; exit 2; }
        if [[ -n "$PCI" ]]; then
            LEVEL_FILE="/sys/bus/pci/devices/${PCI}/power_dpm_force_performance_level"
            LEVEL="$(cat "$LEVEL_FILE" 2>/dev/null || echo unavailable)"
            if [[ "$LEVEL" != profile_standard ]]; then
                echo "WARNING: ${PCI} power_dpm_force_performance_level=${LEVEL}; L2/TCC counters can read low unless it is profile_standard (SQ_WAVES is unaffected)" >&2
            fi
        fi
        HIPCC="$(command -v hipcc || true)"
        [[ -n "$HIPCC" || -z "${ROCM_PATH:-}" ]] || HIPCC="${ROCM_PATH}/bin/hipcc"
        [[ -n "$HIPCC" && -x "$HIPCC" ]] || { echo "hipcc not found on PATH or at ROCM_PATH/bin/hipcc" >&2; exit 2; }
        mkdir -p "$OUT_DIR"
        "$HIPCC" -O2 --offload-arch="$ARCH" "${SCRIPT_DIR}/counter_probe.hip" -o "${OUT_DIR}/counter_probe"
        echo "BUILT ${OUT_DIR}/counter_probe for ${ARCH}"
        printf 'Run (one card visible): '
        printf '%q ' "$GPU_GUARD" run -- rocprofv3 --pmc SQ_WAVES GRBM_COUNT GRBM_GUI_ACTIVE -d "${OUT_DIR}/pmc" -o p --output-format csv -- "${OUT_DIR}/counter_probe"
        printf '\nExpect SQ_WAVES = 131072. APUs/iGPUs may expose fewer counters; a missing counter is reported by rocprofv3, not guessed.\n' ;;
    *) echo "Usage: $0 analyze PATH [options] | capture --out-dir DIR [--live|--dry-run] -- COMMAND [args] | probe --out-dir DIR [--arch gfxNNNN | --pci PCI]" >&2; exit 2 ;;
esac
