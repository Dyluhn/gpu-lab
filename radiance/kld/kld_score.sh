#!/bin/bash
# kld_score.sh -- score one container against a KL reference record: radiance --kld-ref in the
# runtime image, foreground, with a quiet-host preflight before and the amdgpu kernel-log watchdog
# after. Run it under the GPU lock (gpu-lab kl does):  flock <gpu.lock> radiance/kld/kld_score.sh ...
#
# USAGE: radiance/kld/kld_score.sh REF_DIR OUT.json [extra engine flags...]
#   writes OUT.json (the report), OUT.json.rows ([positions, 4] f32: kl, nll_cand, nll_ref, top1),
#   OUT.json.log (the engine's whole log) and OUT.json.cmd (provenance: UTC, image digest, model
#   size, the preflight readings, the full command, the watchdog verdict). Refuses to overwrite any.
#   Extra flags go after KLD_FLAGS; radiance takes the last value of a repeated flag.
#
# Env (every machine and model fact is here, none in the file):
#   KLD_MODEL     required: host path of the .rad container (its directory is mounted read-only)
#   KLD_IMAGE     required: the radiance runtime image (gpu-lab kl passes the release's)
#   KLD_FLAGS     required, may be empty: the engine flags. gpu-lab kl passes the chosen release profile's production
#                 command (deploy/compose/<profile>.yaml) without what the KL mode refuses or forces off
#                 (--num-speculative-tokens: the mode scores the trunk's rows and drafts nothing; --prefix-cache-*:
#                 forced off) and without what it does not use (--host/--port/--api-key*: it does not serve)
#   KLD_VRAM_MIB  default 1024: a discrete card holding more VRAM than this fails the preflight
#                 (one card may drive a display: a few hundred MiB is normal there)
#   KLD_PLUGIN_HOME  optional: a plugin home (kernels/, architectures/, quantizers/) mounted read-only
#                 at /plugins and searched before the image's own (RADIANCE_HOME=/plugins:<image's>), as
#                 harness/tools/gates/speed/run_pass.sh does; unset = the image's plugins only (the baseline's run)
#   KLD_CONFIG    optional, for radiance 2.x (settings only from a YAML file): a one-model configuration, used
#                 INSTEAD of KLD_FLAGS (which must then be empty) and of extra flags (none allowed). gpu-lab kl writes
#                 it and runs it through `radiance --check` first: the model as /models/<KLD_MODEL's file name>,
#                 kld-ref /data/ref, kld-out /data/out/<OUT.json's file name> (the mounts below), no speculation, no
#                 prefix cache. It is copied to OUT.json.yaml, mounted read-only at /etc/radiance/radiance.yaml, and the
#                 engine runs `--config /etc/radiance/radiance.yaml`.
set -euo pipefail

die() { printf 'kld_score: FAIL: %s\n' "$*" >&2; exit 1; }

[ "$#" -ge 2 ] || die "usage: kld_score.sh REF_DIR OUT.json [extra engine flags...]"
ref=$(realpath -e -- "$1") || die "no such reference dir: $1"
out=$(realpath -m -- "$2")
shift 2
: "${KLD_MODEL:?set KLD_MODEL to the host path of the .rad container}"
: "${KLD_IMAGE:?set KLD_IMAGE to the radiance runtime image}"
: "${KLD_CONFIG:=}"
if [ -n "$KLD_CONFIG" ]; then
    [ -z "${KLD_FLAGS:-}" ] && [ "$#" -eq 0 ] \
        || die "KLD_CONFIG is set: radiance 2.x takes its settings only from the file, so no KLD_FLAGS and no extra flags"
    given=$KLD_CONFIG
    KLD_CONFIG=$(realpath -e -- "$given" 2>/dev/null) && [ -f "$KLD_CONFIG" ] || die "no such configuration file: $given"
    KLD_FLAGS=""
fi
: "${KLD_FLAGS?set KLD_FLAGS to the engine flags (gpu-lab kl takes them from the release profile); there is no default}"
: "${KLD_VRAM_MIB:=1024}"
[ -f "$KLD_MODEL" ] || die "KLD_MODEL is not a file: $KLD_MODEL"
home_args=(-e RADIANCE_HOME=/opt/radiance/share/radiance)
if [ -n "${KLD_PLUGIN_HOME:-}" ]; then
    [ -d "$KLD_PLUGIN_HOME" ] || die "KLD_PLUGIN_HOME is not a directory: $KLD_PLUGIN_HOME"
    home_args=(-v "$(realpath "$KLD_PLUGIN_HOME")":/plugins:ro -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance)
fi
[ -f "$ref/kld.json" ] || die "not a finished reference (no kld.json): $ref"
for f in "$out" "$out.rows" "$out.log" "$out.cmd" "$out.yaml"; do [ ! -e "$f" ] || die "refusing to overwrite $f"; done
mkdir -p "$(dirname "$out")"
if [ -n "$KLD_CONFIG" ]; then   # radiance 2.x: the copy beside the report (made after the preflight) is what it reads
    engine_args=(-v "$out.yaml:/etc/radiance/radiance.yaml:ro" "$KLD_IMAGE" --config /etc/radiance/radiance.yaml)
else
    # shellcheck disable=SC2086,SC2206  # KLD_FLAGS is one flag or value per word by construction
    engine_args=("$KLD_IMAGE" --model "/models/$(basename "$KLD_MODEL")" $KLD_FLAGS "$@"
                 --kld-ref /data/ref --kld-out "/data/out/$(basename "$out")")
fi
digest=$(docker image inspect --format '{{.Id}}' "$KLD_IMAGE") || die "no image $KLD_IMAGE"

# ---- preflight: no other GPU client, no inference container, cards near idle, clean kernel log
# the previous lock holder's process can still be tearing down for a few seconds after it releases the lock:
# wait up to 90 s for KFD clients to leave before refusing (same rule as run_pass.sh, 7ce4930)
kfd=$(ls /sys/class/kfd/kfd/proc/ 2>/dev/null | tr '\n' ' ')
for _ in $(seq 1 18); do
    [ -n "$kfd" ] || break
    echo "kld_score: KFD clients present (pids: $kfd) at handoff: waiting 5 s" >&2; sleep 5
    kfd=$(ls /sys/class/kfd/kfd/proc/ 2>/dev/null | tr '\n' ' ')
done
[ -z "$kfd" ] || die "KFD clients present (pids: $kfd) after 90 s -- another process holds a GPU"
# A container that can reach a GPU (/dev/kfd or a /dev/dri node mapped, or privileged) is refused; a CPU-only one
# (another stream's build) is recorded in .cmd -- the rule of radiance/session.sh's precheck.
gpu_ctr=$(for id in $(docker ps -q); do
              docker inspect --format '{{.Name}} {{.HostConfig.Privileged}} {{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}' "$id"
          done | awk '$2 == "true" || / \/dev\/(kfd|dri)/ { sub("^/", "", $1); print $1 }' | tr '\n' ' ')
[ -z "$gpu_ctr" ] || die "containers that can reach a GPU are running: $gpu_ctr"
cpu_ctr=$(docker ps --format '{{.Names}}' | tr '\n' ' ')
cards=""
for dev in /sys/class/drm/card*/device; do
    [ -r "$dev/mem_info_vram_total" ] || continue
    [ "$(cat "$dev/mem_info_vram_total")" -gt $((8 << 30)) ] || continue      # discrete cards only
    used=$(( $(cat "$dev/mem_info_vram_used") >> 20 ))
    cards="$cards $(basename "$(readlink -f "$dev")")=${used}MiB"
    [ "$used" -le "$KLD_VRAM_MIB" ] || die "$(basename "$(readlink -f "$dev")") holds ${used} MiB of VRAM (> KLD_VRAM_MIB $KLD_VRAM_MIB)"
done
klog_pat='amdgpu.*(MES|SMU|ring|timeout|reset|page fault)'
# Before the run, only a card in trouble refuses it: an SMU / ring-timeout / reset line. A page fault (it names its
# ring: "page fault (src_id:0 ring:157 ...)") or an MES line from another job's teardown is recorded, not fatal
# (owner decision 2026-10-11: MES is recoverable; P6 2026-10-12: another job's teardown faults refused runs for 30 min).
# Any amdgpu line DURING the run still invalidates it (below).
pre_klog=$(journalctl -k --since -30min --no-pager | grep -iE "$klog_pat" || true)
pre_fatal=$(printf '%s\n' "$pre_klog" | grep -iE 'amdgpu.*(SMU|ring|timeout|reset)' | grep -viE 'page fault|MES' || true)
[ -z "$pre_fatal" ] || die "amdgpu errors in the kernel log in the last 30 min: $(printf '%s\n' "$pre_fatal" | tail -3)"
pre_n=$(printf '%s\n' "$pre_klog" | grep -c . || true)

start=$(date '+%Y-%m-%d %H:%M:%S')
# KLD_CONTAINER_ENV: NAME=VALUE words for the engine container (e.g. ROCR_VISIBLE_DEVICES), as SPEED_CONTAINER_ENV.
env_args=()
for kv_env in ${KLD_CONTAINER_ENV:-}; do env_args+=(-e "$kv_env"); done
cmd=(docker run --rm --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined
     --security-opt label=disable --init --ulimit memlock=-1
     "${home_args[@]}" "${env_args[@]}"
     -v "$(dirname "$(realpath "$KLD_MODEL")")":/models:ro -v "$ref":/data/ref:ro -v "$(dirname "$out")":/data/out
     "${engine_args[@]}")
[ -z "$KLD_CONFIG" ] || cp -- "$KLD_CONFIG" "$out.yaml"
{
    printf '# kld_score %s UTC (host local %s)\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$start"
    printf '# image %s %s\n# model %s (%s B)\n# ref %s\n' "$KLD_IMAGE" "$digest" "$KLD_MODEL" "$(stat -c %s "$KLD_MODEL")" "$ref"
    printf '# preflight: no KFD clients, no container that can reach a GPU (CPU-only: %s), VRAM%s, no SMU/ring-timeout/reset line in 30 min (%s earlier page-fault/MES line(s), not fatal)\n' \
        "${cpu_ctr:-none}" "$cards" "$pre_n"
    printf '%q ' "${cmd[@]}"; printf '\n'
} > "$out.cmd"

t0=$(date +%s)
status=0
"${cmd[@]}" > "$out.log" 2>&1 || status=$?
printf '# exit %s after %s s\n' "$status" "$(( $(date +%s) - t0 ))" >> "$out.cmd"

hits=$(journalctl -k --since "$start" --no-pager | grep -iE "$klog_pat" || true)
if [ -n "$hits" ]; then
    printf '# WATCHDOG: amdgpu kernel errors during the run -- numbers INVALID:\n%s\n' "$hits" >> "$out.cmd"
    die "amdgpu kernel errors during the run; numbers invalid: $hits"
fi
printf '# watchdog: kernel log clean since %s\n' "$start" >> "$out.cmd"
[ "$status" -eq 0 ] || { tail -20 "$out.log" >&2; die "the engine exited $status (log: $out.log)"; }
[ -f "$out" ] && [ -f "$out.rows" ] || die "the engine exited 0 but wrote no report (log: $out.log)"
printf '# rows sha256 %s\n' "$(sha256sum "$out.rows" | cut -d' ' -f1)" >> "$out.cmd"
grep -E 'kld: (KLD mean|top-1)' "$out.log" || true
printf 'kld_score: OK %s (rows sha256 %s)\n' "$out" "$(sha256sum "$out.rows" | cut -c1-16)"
