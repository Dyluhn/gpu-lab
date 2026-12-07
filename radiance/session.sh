#!/bin/bash
# session.sh -- one GPU session on ONE named card or a LIST of them (comma-separated, for tensor parallel), with the
# hygiene every sample needs: the queue's suites and kbench jobs run under it. Nothing about the machine, the model or
# a plugin is in here: the cards, the lock, the image and the device-check binary are arguments or environment.
#
#   radiance/session.sh <pci address>[,<pci address>...] <lock file> <log dir> -- <command...>
#
# <command> runs ON THE HOST in the current directory (the worktree; the queue runs it there) while one container of
# $GPU_LAB_IMAGE is up for the session with that directory mounted at /work and the listed cards made its devices
# 0..n-1 (HIP_VISIBLE_DEVICES=<their HIP indices>, device i = the i-th listed); its name is in $GPU_LAB_CONTAINER.
# Run device work in it with radiance/in_container.sh, so host-side tools stay on the host. Under the lock (flock
# <lock file>, held for the whole session and nothing else), before the command:
#   - the amdgpu kernel-log watchdog (below) since the session started;
#   - precheck: no KFD client, no running container that can reach a GPU (/dev/kfd or a /dev/dri node mapped in, or
#     privileged; a CPU-only container is logged, not refused), every listed card's VRAM in use under its idle
#     allowance -- GPU_LAB_VRAM_IDLE_MB, or for a card driving a display (a connected DRM connector: the desktop holds
#     0.5-1.3 GB there) GPU_LAB_VRAM_DISPLAY_MB -- its baseline logged. A failure stops the session (exit 3) before
#     anything runs. KFD clients still tearing down after the previous lock holder are waited for first;
#   - each card's HIP index looked up and PROVEN from inside the container: GPU_LAB_DEVCHECK must list exactly the
#     listed cards, device i at the i-th address (exit 4 otherwise);
#   - one clock sampler a card (harness/tools/calib/clocks.py beside this file) for the session: clocks.jsonl for the
#     first card, clocks-<pci>.jsonl for the others.
# After it: the watchdog again -- any SMU/ring/timeout/reset/page-fault line invalidates everything the session
# measured (exit 3); MES lines are logged with their time and card, not fatal (the firmware recovers from them) --
# and a clock summary (median sclk/mclk) in <log dir>/session.log. The command's output is <log dir>/job.log.
#
# Environment:
#   GPU_LAB_IMAGE          required: the session container's image (the queue passes its build_image or trace_image)
#   GPU_LAB_DEVCHECK       required: a binary inside the worktree (path relative to it) that prints "visible <n>" and
#                          one "device <i> pci <domain:bus:dev.fn> <arch>" line a HIP device, PCI address in lower
#                          case (hipGetDeviceCount, hipDeviceGetPCIBusId); no kernel need run
#   GPU_LAB_CARD_SCOPED    1: two single-card jobs may run at once on DIFFERENT cards, each under its own card's lock:
#                          a KFD client counts only if it holds VRAM on a listed card
#                          (/sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id>), and containers with GPU devices are logged,
#                          not refused (a job on the other card maps /dev/kfd too). Unset: the whole-machine check
#   GPU_LAB_VRAM_IDLE_MB   256;  GPU_LAB_VRAM_DISPLAY_MB 1536
#   GPU_LAB_HANDOFF_S      90: how long KFD clients may take to leave at lock handoff
#   GPU_LAB_TIMEOUT        1800: seconds the command (and each devcheck container) may run
# Exit: 2 usage or a missing card or setting, 3 precheck or watchdog, 4 the cards could not be proven, else the
# command's own exit code.
#
# Decision (2026-11-17): this runner is gpu-lab's own. The queue used to run the worker's tests/gpu/run_gpu.sh from
# a plugin repository, which tied GPU jobs to one plugin's layout and env names, ran a script the worker can edit on
# the host, and gave each worktree whatever hygiene its branch carried. This is that script's plugin-independent part
# (radiance-exl3 tests/gpu/run_gpu.sh, Apache-2.0, the card-scoped version) with its names changed. Cost: gpu-lab now
# owns ~160 lines of bash that only a live GPU run exercises (the CPU tests cover its refusals); the plugin's copy
# can drift from this one; and a worktree must still build a device-check binary to the contract above and the queue
# config must name it.
set -euo pipefail

[ "$#" -ge 5 ] && [ "$4" = "--" ] || { echo "usage: $0 <pci>[,<pci>...] <lock> <log dir> -- <command...>" >&2; exit 2; }
pcis_arg=$(echo "$1" | tr 'A-F' 'a-f'); lock=$2; out=$3; shift 4
IFS=, read -r -a pcis <<< "$pcis_arg"
pci=${pcis[0]}
here=$(cd "$(dirname "$0")" && pwd)
work=$(pwd -P)
image=${GPU_LAB_IMAGE:-}; devcheck=${GPU_LAB_DEVCHECK:-}
[ -n "$image" ] || { echo "set GPU_LAB_IMAGE to the session container image" >&2; exit 2; }
[ -n "$devcheck" ] || { echo "set GPU_LAB_DEVCHECK to the device-check binary, relative to the worktree" >&2; exit 2; }
idle_mb=${GPU_LAB_VRAM_IDLE_MB:-256}
display_mb=${GPU_LAB_VRAM_DISPLAY_MB:-1536}
for p in "${pcis[@]}"; do
    [ -r "/sys/bus/pci/devices/$p/mem_info_vram_used" ] || { echo "no amdgpu card at $p" >&2; exit 2; }
done
mkdir -p "$out"
log=$out/session.log

if [ -z "${GPU_LAB_IN_LOCK:-}" ]; then
    GPU_LAB_IN_LOCK=1 exec flock "$lock" "$0" "$pcis_arg" "$lock" "$out" -- "$@"
fi

since=$(date '+%Y-%m-%d %H:%M:%S')
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$log"; }
watchdog() {
    local all mes hits
    all=$(journalctl -k --since "$since" --no-pager -o short-iso 2>/dev/null |
          grep -iE 'amdgpu.*(MES|SMU|ring|timeout|reset|page fault)' || true)
    mes=$(printf '%s\n' "$all" | grep -iE 'MES' || true)
    hits=$(printf '%s\n' "$all" | grep -viE 'MES' | grep -v '^$' || true)
    if [ -n "$mes" ]; then
        say "watchdog: amdgpu MES lines since $since (logged, not fatal):"
        printf '%s\n' "$mes" | tee -a "$log"
    fi
    if [ -n "$hits" ]; then
        say "FAIL watchdog: amdgpu kernel-log lines since $since -- every number of this session is invalid:"
        printf '%s\n' "$hits" | tee -a "$log"
        return 3
    fi
    say "watchdog clean since $since$([ -n "$mes" ] && echo ' (MES lines logged above)')"
}
dock() {   # dock <name> <env...> -- <command...>
    local name=$1; shift
    local envs=()
    while [ "$1" != "--" ]; do envs+=(-e "$1"); shift; done; shift
    timeout "${GPU_LAB_TIMEOUT:-1800}" docker run --rm --name "$name" --device /dev/kfd --device /dev/dri \
        --security-opt seccomp=unconfined --security-opt label=disable "${envs[@]}" \
        -v "$work":/work -w /work "$image" "$@"
}

say "session start: pci=$pcis_arg image=$image ($(docker image inspect --format '{{.Id}}' "$image")) work=$work head=$(git -C "$work" rev-parse --short HEAD 2>/dev/null || echo none)$(git -C "$work" diff --quiet 2>/dev/null || echo '+dirty')"
watchdog || exit 3
kfd_on_listed() {   # pids of KFD clients that count (see GPU_LAB_CARD_SCOPED)
    local pr pc g loc n bus dev fn
    for pr in /sys/class/kfd/kfd/proc/*; do
        [ -d "$pr" ] || continue
        if [ -z "${GPU_LAB_CARD_SCOPED:-}" ]; then basename "$pr"; continue; fi
        for pc in "${pcis[@]}"; do
            bus=$((16#$(echo "$pc" | cut -d: -f2))); dev=$((16#$(echo "$pc" | cut -d: -f3 | cut -d. -f1))); fn=$(echo "$pc" | cut -d. -f2)
            loc=$(( (bus << 8) | (dev << 3) | fn )); g=""
            for n in /sys/class/kfd/kfd/topology/nodes/*; do
                if grep -qx "location_id $loc" "$n/properties" 2>/dev/null; then g=$(cat "$n/gpu_id"); fi
            done
            if [ -n "$g" ] && [ "$(cat "$pr/vram_$g" 2>/dev/null || echo 0)" -gt 0 ]; then basename "$pr"; break; fi
        done
    done
    return 0   # set -e / pipefail: a false test as the last command must not end the session
}
# The previous lock holder's process can still be tearing down for a few seconds after it releases the lock (an
# engine pass's server was refused at every handoff of a series): wait for KFD clients to leave. The precheck judges.
for _ in $(seq 1 $(( ${GPU_LAB_HANDOFF_S:-90} / 5 ))); do
    [ -z "$(kfd_on_listed)" ] && break
    sleep 5
done
kfd=$(kfd_on_listed | wc -l); ctr=$(docker ps -q | wc -l)
gpu_ctr=$(for id in $(docker ps -q); do
              docker inspect --format '{{.Name}} {{.HostConfig.Privileged}} {{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}' "$id"
          done | awk '$2 == "true" || / \/dev\/(kfd|dri)/ { sub("^/", "", $1); print $1 }' | tr '\n' ' ')
if [ -n "${GPU_LAB_CARD_SCOPED:-}" ] && [ -n "$gpu_ctr" ]; then say "card-scoped: containers with GPU devices logged, not refused: ${gpu_ctr% }"; gpu_ctr=""; fi
# A card with a connected display connector holds the desktop's buffers: its own allowance, and its baseline logged.
drives_display() { cat "/sys/bus/pci/devices/$1"/drm/card*/card*-*/status 2>/dev/null | grep -qx connected; }
busy=0
for p in "${pcis[@]}"; do
    d=/sys/bus/pci/devices/$p
    vram=$(( $(cat "$d/mem_info_vram_used") / 1048576 )); gtt=$(( $(cat "$d/mem_info_gtt_used") / 1048576 ))
    lim=$idle_mb; role=""
    if drives_display "$p"; then lim=$display_mb; role=" display(allowance ${display_mb} MB)"; fi
    if [ "${#pcis[@]}" -eq 1 ] && [ -z "$role" ]; then
        say "precheck kfd_clients=$kfd gpu_containers=[${gpu_ctr% }] containers=$ctr vram_used_mb=$vram gtt_used_mb=$gtt loadavg=$(cut -d' ' -f1-3 /proc/loadavg)"
    else
        say "precheck $p$role kfd_clients=$kfd gpu_containers=[${gpu_ctr% }] containers=$ctr vram_used_mb=$vram gtt_used_mb=$gtt loadavg=$(cut -d' ' -f1-3 /proc/loadavg)"
    fi
    if [ "$vram" -gt "$lim" ]; then say "FAIL precheck: $p has $vram MB of VRAM in use (allowance $lim MB)"; busy=1; fi
done
if [ "$kfd" -ne 0 ] || [ -n "$gpu_ctr" ] || [ "$busy" -ne 0 ]; then
    say "FAIL precheck: card not idle (kfd: $(kfd_on_listed | tr '\n' ' ') containers with a GPU: $gpu_ctr)"
    exit 3
fi

# The HIP indices: devcheck with every card visible, the line naming each listed card; then proven with only the
# listed ones visible: device i at the i-th listed address, and nothing else.
all=$(dock "gpu-lab-dev-$$" -- "$devcheck") || { say "FAIL devcheck ($devcheck): $all"; exit 4; }
idx=""
for p in "${pcis[@]}"; do
    i=$(echo "$all" | sed -n "s/^device \([0-9]*\) pci $p .*/\1/p" | head -1)
    [ -n "$i" ] || { say "FAIL: HIP lists no device at $p: $(echo "$all" | tr '\n' ' ')"; exit 4; }
    idx=${idx:+$idx,}$i
done
proven() {   # proven <devcheck output>: exactly the listed cards, in the listed order
    echo "$1" | grep -q "^visible ${#pcis[@]}$" || return 1
    local k=0 q
    for q in "${pcis[@]}"; do echo "$1" | grep -q "^device $k pci $q " || return 1; k=$((k + 1)); done
}
one=$(dock "gpu-lab-dev1-$$" "HIP_VISIBLE_DEVICES=$idx" -- "$devcheck")
proven "$one" || { say "FAIL: HIP_VISIBLE_DEVICES=$idx does not show exactly $pcis_arg: $(echo "$one" | tr '\n' ' ')"; exit 4; }
if [ "${#pcis[@]}" -eq 1 ]; then
    say "card $pci is HIP index $idx; with HIP_VISIBLE_DEVICES=$idx: $(echo "$one" | tr '\n' ' ')"
else
    say "cards $pcis_arg are HIP indices $idx; with HIP_VISIBLE_DEVICES=$idx: $(echo "$one" | tr '\n' ' ')"
fi

clocks=$here/harness/tools/calib/clocks.py
cpid=
clk_file() { if [ "$1" = "$pci" ]; then echo "$out/clocks.jsonl"; else echo "$out/clocks-$1.jsonl"; fi; }
if [ -x "$(command -v python3)" ] && [ -f "$clocks" ]; then
    for p in "${pcis[@]}"; do
        python3 "$clocks" "$p" "$(clk_file "$p")" 0.25 2>>"$log" &
        cpid="$cpid $!"
    done
fi
export GPU_LAB_CONTAINER="gpu-lab-gpu-$$"
docker run -d --rm --name "$GPU_LAB_CONTAINER" --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined \
    --security-opt label=disable -e "HIP_VISIBLE_DEVICES=$idx" -v "$work":/work -w /work "$image" sleep infinity >/dev/null
trap 'docker rm -f "$GPU_LAB_CONTAINER" >/dev/null 2>&1 || true; [ -n "$cpid" ] && kill $cpid 2>/dev/null || true' EXIT
inside=$(docker exec "$GPU_LAB_CONTAINER" "$devcheck")
proven "$inside" || { say "FAIL: the session container does not show exactly $pcis_arg: $(echo "$inside" | tr '\n' ' ')"; exit 4; }
rc=0
say "run (host, container $GPU_LAB_CONTAINER): $*"
timeout "${GPU_LAB_TIMEOUT:-1800}" "$@" > "$out/job.log" 2>&1 || rc=$?
docker rm -f "$GPU_LAB_CONTAINER" >/dev/null 2>&1 || true
[ -n "$cpid" ] && kill $cpid 2>/dev/null || true
say "job exit $rc (output: $out/job.log)"
for p in "${pcis[@]}"; do
  cf=$(clk_file "$p")
  [ -f "$cf" ] || continue
  [ "${#pcis[@]}" -gt 1 ] && printf '%s ' "$p" | tee -a "$log"
  python3 - "$cf" <<'EOF' | tee -a "$log"
import json, statistics, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
busy = [r for r in rows if r.get("busy", 100) > 50] or rows
med = lambda k: statistics.median([r[k] for r in busy if r.get(k) is not None]) if any(r.get(k) is not None for r in busy) else None
print(f"clocks ({rows[0]['src'] if rows else 'none'}, {len(busy)} busy samples of {len(rows)}): "
      f"sclk median {med('sclk')} MHz, mclk median {med('mclk')} MHz, mclk max {max((r.get('mclk') or 0) for r in rows) if rows else None} MHz")
EOF
done
watchdog || exit 3
exit "$rc"
