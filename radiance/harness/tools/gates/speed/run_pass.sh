#!/bin/bash
# run_pass.sh -- ONE speed pass of a .rad container: a fresh server in the radiance runtime image with
# the production flags, the measurement set run against it, everything that explains the numbers
# captured beside them, and a clean stop. The same pass measures a stock container and one served with a plugin
# home, unchanged. From radiance-exl3 (Apache-2.0).
#
#   tools/gates/speed/run_pass.sh <container.rad> <label> <outdir> [plugin home]
#
# Writes <outdir>/<label>/ and refuses to overwrite it. tools/gates/speed/summarize.py reads passes.
#
# ONE PASS, in this order, against ONE server started for it (a pass is a boot: the engine reads the
# card's "already held" VRAM once at startup and sizes its VRAM split from it, and that reading moves
# by ~29 MiB from boot to boot -- RidgeFill notes/stagee.md -- so the spread between passes is the
# spread a different container will be judged against, and it must include that):
#   ident     radiance scripts/ident.sh: 6 hashes (3 temperatures x 2 questions). FIRST, so every pass
#             asks it of a fresh server -- across passes that is R8 (identical over restarts)
#   cstep2    scripts/cstep2.sh LEVELS=<SPEED_CSTEP2_LEVELS> MT=<SPEED_CSTEP2_MT>, ONE invocation as the author runs
#             it: steady-state decode ms/step, tokens/step, MTP accept%. The levels go into pass.json
#             (cstep2_levels): summarize.py assigns the server's per-request log lines to levels in that order.
#             ANSWERS CHECKED. Both scripts run under checked_run.py beside this file, which records every request
#             they make and fails the step unless each answered 200 (and a chat completion with content): ident.sh
#             hashes the reply's content without looking at it, so a server answering 404 (radiance 2.x, for a
#             model id the configuration does not name) gave six identical hashes of `null` -- a silent false pass.
#             STALLS. On this deployment the engine sometimes idles BOTH cards together for 0.5-14 s
#             inside a step with the host quiet (2026-10-11: 7 of 11 baseline passes); one inside a 6 s
#             window reads as a 5-14% slower level. summarize.py recovers each level's time window from
#             the server's per-request log lines and flags a level STALLED when either card's clock
#             sampler reads under 95% busy in [level start + 3 s, + 12 s] (the stretch cstep2 samples),
#             and SPLIT when the level's requests were admitted in more than one scheduler step.
#             REJECTED (2026-10-11, base-p6..p8): one cstep2 invocation per level. It gave each level a
#             window directly but split the admission of a level's requests in 5 of 9 level runs at
#             C >= 2 (0 of 24 as one invocation) and moved C=4/C=8 by up to 4.8%.
#             MT is raised from the script's 900 because with the production
#             MTP depth a 900-token sequence ENDS INSIDE the sampling window at C=1, 2 and 4 (measured
#             2026-10-11: ~2.6 tokens a step, done in ~7 s, and cstep2 flags "count moved to 0"). MT only
#             moves the END of each sequence; the window cstep2 samples (3 s after all C run, 6 s long)
#             is the same stretch of generation either way.
#   fnpf-8k   scripts/fnpf.sh N=8000, fnpf-24k N=24000: prefill tok/s at the 2048 chunk (warm + 3 reps)
#   fnconc    scripts/fnconc.sh C=4 DEC=300 PROMPT=24000: a 24K prefill beside 4 decoders, both halves
#   ttft-c1   ttft.py: TTFT of SPEED_TTFT_TOKENS-token prompts, one at a time: 6 warm-up requests left
#             out (the server settles on the new text over the first ~4), then 9 measured
#   ttft-c8   ttft.py: 8 at once, 1 warm-up burst, then 4 measured bursts (32 requests)
#   contract  opt-in (SPEED_STEPS names it): the serving contract, gpu-lab's contract/README.md, run by
#             SPEED_CONTRACT_BIN against this pass's server into <pass>/contract/. Its verdict (exit 0 pass, 1 fail,
#             3 incomplete) is a measured result, not a broken step: only another exit code fails the pass. The
#             runner's exit code is written to <pass>/contract/rc.
# After each step: /stats (scheduler counters, draft acceptance; per-layer expert residency when the model has
# experts) and /metrics.
# Throughout: both cards' clocks (tools/calib/clocks.py: the LACT daemon, else sysfs DPM levels) and
# the host load (hostload.py: load average, and the CPU the server used vs everything else).
#
# THE FLAGS are SPEED_FLAGS, required: there is no default set, because flags are a fact of the model being served.
# gpu-lab passes the chosen release profile's production command (the release's deploy/compose/<profile>.yaml,
# without --model/--host/--port/--api-key*) or the flags it was given. The harness adds --host 0.0.0.0
# --port <SPEED_PORT> (the port is published on 127.0.0.1 only, so no API key) and mounts a FRESH empty
# directory per pass at /kvcache for the disk tier (persistent: a server that found the last pass's sessions there
# would answer from them).
# THE CONFIGURATION instead, for radiance 2.x (settings only from a YAML file): SPEED_CONFIG names a one-model file
# (gpu-lab writes it and runs it through `radiance --check` first); SPEED_FLAGS and SPEED_EXTRA_FLAGS must then be
# empty. It is copied into the pass dir (radiance.yaml), mounted read-only at /etc/radiance/radiance.yaml and the
# server runs `--config /etc/radiance/radiance.yaml`. The file names the model as /models/<its file name>, listens on
# 0.0.0.0 port SPEED_PORT (refused here otherwise) and, when it has a disk tier, puts it at /kvcache. pass.json's
# "flags" is then the file without comments or its model line, on one line, so passes that differ only in the
# model file still read as the same settings.
#
# HYGIENE. Before the server starts: with SPEED_MIN_MEM_GIB set, MemAvailable >= it, and with
# SPEED_MAX_SWAPIN_PPS set, swap-in <= it pages/s over 5 s (waited for, each reason logged; host LOAD is recorded,
# never waited on: owner decision 2026-10-11), no process holds /dev/kfd (idle containers with the devices mapped are
# recorded), every discrete card is under SPEED_VRAM_MIB of VRAM, nothing answers on the port, and the kernel log of
# the last 30 min has no amdgpu SMU/ring/timeout/reset line (MES lines: recorded). With SPEED_LOCK set, the GPU lock
# file is taken after those and held for this pass only.
# Verdict (pass.json, and the exit code):
#   valid         0
#   failed        1  the server or a step failed: no numbers
#   contaminated  4  a process outside the server held the GPU during the measurement. Host load is
#                    recorded beside every pass (load average, the CPU the server used vs everything else)
#                    and never discards or delays one (owner decision 2026-10-11: "work through the noise")
#   invalid       5  an amdgpu SMU/ring/timeout/reset/page-fault line in the kernel log between
#                    the server's start and the end of the measurement (MES lines: recorded only, below)
# and exit 6 whatever the verdict when a SMU/ring/timeout/reset line appears while the server
# stops: the machine needs attention before any further GPU work. Page faults while it stops are
# recorded, not fatal: radiance's release profile faults the card as a server stops after long
# prompts, stock included (RidgeFill notes/rebase-master.md).
# Usage errors exit 2; a refusal before anything started (busy GPU, host never quiet) exits 3.
#
# Environment (no machine fact is in this file):
#   RADIANCE_SRC        radiance source tree at the pinned release (default <repo>/data/radiance-src):
#                       the measurement scripts and fnpf's corpus come from it; its HEAD must be the
#                       commit in <repo>/RADIANCE_VERSION when it is a git checkout
#   SPEED_IMAGE         default stilldeadcode/radiance:<tag in RADIANCE_VERSION>
#   SPEED_FLAGS         required, may be empty: the server flags (above; a different set is a different benchmark)
#   SPEED_EXTRA_FLAGS   appended after SPEED_FLAGS (e.g. --kernels for a plugin home); default none. radiance takes
#                       the last value of a repeated flag, so a production value can be overridden here
#   SPEED_NOTE          free text recorded in provenance.txt and pass.json (e.g. why a flag deviates); default none
#   SPEED_PORT          8100
#   SPEED_LOCK          a lock file to hold for the pass (flock); default none (the caller locks)
#   SPEED_MAX_LOAD      3 (recorded in pass.json; no longer a gate)
#   SPEED_MIN_MEM_GIB   unset = no memory gate. A production profile can pin ~70 GB of host RAM a server (n-gram
#                       table, host pool, prefix host tier); on a host with a desktop the first P6 pass ran into
#                       a page-allocation failure and an amdgpu MES timeout (2026-10-11), hence a gate
#   SPEED_MAX_SWAPIN_PPS  unset = no swap-in gate; pages/s from /proc/vmstat pswpin over 5 s
#   SPEED_MEM_ABORT_GIB unset = off. While the server is up, MemAvailable is read every second; under this the
#                       server is stopped at once (docker stop -t 5) and the pass is INVALID "memory" -- before the
#                       kernel's OOM-killer picks a desktop application (2026-10-11 23:31Z: a baseline server at 80.6
#                       GB anon, with zram holding 8.9 GB, ran the host out; the OOM-killer took the ChatGPT app
#                       first, then the server, and the pass then polled a dead server for 12 min)
#   SPEED_QUIET_FILE    unset = none. A marker file (label, pid, UTC) written once the preflight passes and removed
#                       when the pass ends however it ends; nothing waits on it
#   SPEED_WARMUP_MAX_S  unset/0 = no warm-up. Else, after /health and before the measured steps, rounds of the pass's
#                       own 8K prefill (fnpf.sh) and a 128-token greedy decode until the server's cgroup read from
#                       disk under SPEED_WARMUP_MBS (20) MB/s over a window of >= 30 s, or this many seconds passed.
#                       WHY: weights outside VRAM (an MoE model's streamed experts, a host pool) come through the
#                       page cache; two large containers alternating with little cache left beside the pinned host
#                       memory start a pass warm or cold depending on which one ran last (2026-10-11: 250-300 MB/s
#                       of reads in one arm's pass, ~0 in the other's). The same warm-up for both arms removes that bias; its
#                       duration, rounds and bytes read go into pass.json
#   SPEED_QUIET_WAIT_S  3600: how long to wait for a quiet host before refusing
#   SPEED_VRAM_MIB      1024: per-card VRAM ceiling before the start (a display card holds a few hundred)
#   SPEED_SERVE_TIMEOUT 1800 s for /health
#   SPEED_CONTAINER_ENV space-separated NAME=VALUE pairs passed into the server container with -e, e.g.
#                       "HIP_VISIBLE_DEVICES=1" to serve a tp1 pass on the second card; default none.
#   SPEED_MOUNTS        space-separated HOST:TARGET files mounted read-only over the image, e.g. a patched build's
#                       /opt/radiance files (gpu-lab --overlay); each one's sha256 goes into provenance.txt. Default none
#   SPEED_KV_PARENT     where the per-pass disk-tier directory is made (default <outdir>); deleted at the
#                       pass's end. The engine sizes its store files to the cap at once (ftruncate: 128 GiB
#                       APPARENT, sparse); what is allocated is what was written, a few GiB a pass
#   SPEED_TTFT_TOKENS   256 (8 x 256 = one 2048-token step for the C=8 burst)
#   SPEED_ACCEPT_CORPUS frozen JSONL prompts; required when SPEED_STEPS explicitly names accept
#   SPEED_ACCEPT_MAX_TOKENS 256; SPEED_ACCEPT_REPEAT_FIRST 20: acceptance request length and controls
#   SPEED_ACCEPT_CONC   8: acceptance requests in flight (each reply carries its own draft counts)
#   SPEED_CONFIG        unset = flags (above). A radiance 2.x configuration file (above)
#   SPEED_CONTRACT_BIN  the contract runner (gpu-lab's bin/gpu-lab-contract); required when SPEED_STEPS names contract
#   SPEED_CONTRACT      the contract file (gpu-lab's contract/contracts/*.yaml); required with it
#   SPEED_CONTRACT_MODEL the model id the runner asks for (default m, the entry gpu-lab's 2.x file names)
#   SPEED_CONTRACT_ARGS more runner arguments, one word each (SOL inputs, --spec-depth, --max-num-seqs, ...)
#   SPEED_CSTEP2_LEVELS "1 2 4 8": cstep2's concurrency levels, in the order it runs them (recorded in pass.json)
#   SPEED_CSTEP2_MT     3000: tokens each cstep2 sequence generates (above)
#   SPEED_CSTEP2_DISTINCT 0 (default): radiance's scripts/cstep2.sh. 1: cstep2_distinct.sh beside this script, the same
#                       script except that request i of C starts its prompt with "Request i of C." (P10-K2, 2026-10-15).
#                       WHY: radiance's cstep2 sends C IDENTICAL prompts at temperature 0, so sequences admitted in one
#                       step decode the same tokens and every decode row routes to the same experts (an MoE model at
#                       C=4 reads ~10 live experts with 4 rows each, not ~38); a request admitted a step late (a mixed
#                       prefill+decode step) desyncs its level and the step reads more experts -- the level goes
#                       bimodal from pass to pass (mini C=2 3.36 vs 3.61 ms, C=4 3.84 vs 4.07, tracking the pass's
#                       steps_mixed). Distinct prompts make the rows route independently, as served traffic does. The
#                       default stays radiance's so A/Bs already queued keep their method; the provenance says which ran.
# Needs: bash, docker, curl, jq, python3, flock, journalctl, awk.
set -euo pipefail

die() { printf 'run_pass: %s\n' "$*" >&2; exit "${2:-2}"; }
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)

[ "$#" -ge 3 ] && [ "$#" -le 4 ] || die "usage: run_pass.sh <container.rad> <label> <outdir> [plugin home]"
model=$(realpath -e -- "$1" 2>/dev/null) || die "no such container: $1"
[ -f "$model" ] || die "not a file: $1"
label=$2
[[ "$label" =~ ^[A-Za-z0-9._-]+$ ]] || die "label must be [A-Za-z0-9._-]+: $label"
outdir=$(realpath -m -- "$3")
plugins=""
if [ "$#" -eq 4 ]; then plugins=$(realpath -e -- "$4" 2>/dev/null) && [ -d "$plugins" ] || die "plugin home is not a directory: $4"; fi
pd=$outdir/$label
[ ! -e "$pd" ] || die "refusing to overwrite $pd"
for t in docker curl jq python3 flock journalctl awk; do command -v "$t" >/dev/null || die "$t is not on PATH"; done

# gpu-lab: the release is an argument (RADIANCE_PIN="<tag> <commit>", set by the gpu-lab CLI from its release table);
# without it, the repo root's RADIANCE_VERSION file as before.
if [ -n "${RADIANCE_PIN:-}" ]; then
    pin=${RADIANCE_PIN%% *}; pin_commit=${RADIANCE_PIN#* }
else
    [ -r "$repo/RADIANCE_VERSION" ] || die "no RADIANCE_VERSION at the repo root $repo (the pinned release: '<tag> <commit>'), and no RADIANCE_PIN"
    pin=$(cut -d' ' -f1 "$repo/RADIANCE_VERSION"); pin_commit=$(cut -d' ' -f2 "$repo/RADIANCE_VERSION")
fi
: "${RADIANCE_SRC:=$repo/data/radiance-src}"
: "${SPEED_IMAGE:=stilldeadcode/radiance:$pin}"
: "${SPEED_CONFIG:=}"
if [ -n "$SPEED_CONFIG" ]; then
    [ -z "${SPEED_FLAGS:-}${SPEED_EXTRA_FLAGS:-}" ] || die "SPEED_CONFIG is set: radiance 2.x takes its settings only from the file, so SPEED_FLAGS and SPEED_EXTRA_FLAGS must be empty"
    given=$SPEED_CONFIG
    SPEED_CONFIG=$(realpath -e -- "$given" 2>/dev/null) && [ -f "$SPEED_CONFIG" ] || die "no such configuration file: $given"
    SPEED_FLAGS=""
fi
: "${SPEED_FLAGS?set SPEED_FLAGS to the server flags (gpu-lab takes them from the release profile); there is no default}"
: "${SPEED_EXTRA_FLAGS:=}"
: "${SPEED_NOTE:=}"
: "${SPEED_PORT:=8100}"
: "${SPEED_LOCK:=}"
: "${SPEED_MAX_LOAD:=3}"
: "${SPEED_MIN_MEM_GIB:=}"
: "${SPEED_MAX_SWAPIN_PPS:=}"
: "${SPEED_MEM_ABORT_GIB:=}"
: "${SPEED_QUIET_FILE:=}"
: "${SPEED_WARMUP_MAX_S:=0}"
: "${SPEED_WARMUP_MBS:=20}"
: "${SPEED_QUIET_WAIT_S:=3600}"
: "${SPEED_VRAM_MIB:=1024}"
: "${SPEED_SERVE_TIMEOUT:=1800}"
SPEED_KV_PARENT=$(realpath -m -- "${SPEED_KV_PARENT:-$outdir}")
: "${SPEED_TTFT_TOKENS:=256}"
: "${SPEED_CSTEP2_MT:=3000}"
: "${SPEED_CSTEP2_DISTINCT:=0}"
: "${SPEED_CSTEP2_LEVELS:=1 2 4 8}"
[[ "$SPEED_CSTEP2_LEVELS" =~ ^[0-9]+( [0-9]+)*$ ]] || die "SPEED_CSTEP2_LEVELS is whole numbers separated by single spaces, not '$SPEED_CSTEP2_LEVELS'"
if [ -n "$SPEED_CONFIG" ]; then
    grep -Eq "^  port: \"?$SPEED_PORT\"?\$" "$SPEED_CONFIG" \
        || die "$SPEED_CONFIG does not listen on port $SPEED_PORT (server.port), where the pass publishes and asks"
fi
# Acceptance is opt-in even when the ordinary steps select all.
want() {
    case " ${SPEED_STEPS:-all} " in *" $1 "*) return 0;; esac
    case $1 in accept|contract) return 1;; esac
    case " ${SPEED_STEPS:-all} " in *" all "*) return 0;; esac
    return 1
}
if want accept; then
    [ -n "${SPEED_ACCEPT_CORPUS:-}" ] || die "accept requires SPEED_ACCEPT_CORPUS"
    [ -r "$SPEED_ACCEPT_CORPUS" ] || die "cannot read SPEED_ACCEPT_CORPUS: $SPEED_ACCEPT_CORPUS"
fi
if want contract; then
    [ -n "${SPEED_CONTRACT_BIN:-}" ] && [ -x "$SPEED_CONTRACT_BIN" ] || die "contract requires an executable SPEED_CONTRACT_BIN"
    [ -n "${SPEED_CONTRACT:-}" ] && [ -r "$SPEED_CONTRACT" ] || die "contract requires a readable SPEED_CONTRACT"
fi
S=$RADIANCE_SRC/scripts
for s in ident.sh cstep2.sh fnpf.sh fnconc.sh; do [ -r "$S/$s" ] || die "RADIANCE_SRC has no scripts/$s: $RADIANCE_SRC"; done
[ -r "$here/checked_run.py" ] || die "no $here/checked_run.py (it checks the answers of ident and cstep2)"
case $SPEED_CSTEP2_DISTINCT in
  0) cstep2_sh=$S/cstep2.sh ;;
  1) cstep2_sh=$here/cstep2_distinct.sh; [ -r "$cstep2_sh" ] || die "SPEED_CSTEP2_DISTINCT=1 but no $cstep2_sh" ;;
  *) die "SPEED_CSTEP2_DISTINCT is 0 or 1, not '$SPEED_CSTEP2_DISTINCT'" ;;
esac
src_head=$(git -C "$RADIANCE_SRC" rev-parse HEAD 2>/dev/null || echo "not a git checkout")
[ "$src_head" = "not a git checkout" ] || [ "$src_head" = "$pin_commit" ] \
    || die "RADIANCE_SRC is at $src_head, not the pinned $pin $pin_commit"
digest=$(docker image inspect --format '{{.Id}}' "$SPEED_IMAGE" 2>/dev/null) || die "no image $SPEED_IMAGE (pull it)"

mkdir -p "$pd/steps"
log=$pd/pass.log
say() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$log"; }
load1() { cut -d' ' -f1 /proc/loadavg; }
mem_avail_gib() { awk '/^MemAvailable:/ {printf "%.1f", $2 / 1048576}' /proc/meminfo; }
swap_used_gib() { awk '/^SwapTotal:/ {t = $2} /^SwapFree:/ {f = $2} END {printf "%.1f", (t - f) / 1048576}' /proc/meminfo; }
swapin_pps() { local a b; a=$(awk '/^pswpin /{print $2}' /proc/vmstat); sleep 5; b=$(awk '/^pswpin /{print $2}' /proc/vmstat); echo $(( (b - a) / 5 )); }
not_quiet() {   # prints why the host is not quiet; nothing when it is
    local s
    if [ -n "$SPEED_MIN_MEM_GIB" ] && gt "$SPEED_MIN_MEM_GIB" "$(mem_avail_gib)"; then
        echo "MemAvailable $(mem_avail_gib) GiB < $SPEED_MIN_MEM_GIB;"; fi
    if [ -n "$SPEED_MAX_SWAPIN_PPS" ]; then s=$(swapin_pps); [ "$s" -le "$SPEED_MAX_SWAPIN_PPS" ] || echo "swap-in $s pages/s > $SPEED_MAX_SWAPIN_PPS;"; fi
    return 0
}
gt() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a > b) }'; }
# An amdgpu MES line ("MES(1) failed to respond to msg=INVALIDATE_TLBS") is recoverable (owner decision 2026-10-11): it is
# recorded beside the pass (pass.json mes_lines) and neither invalidates it nor blocks the next one. SMU, ring,
# timeout, reset and page-fault lines without MES in them still do.
klog_pat='amdgpu.*(MES|SMU|ring|timeout|reset|page fault)'
klog_fatal='amdgpu.*(SMU|ring|timeout|reset)'
no_mes() { grep -v 'MES' || true; }
# A page-fault line names its ring ("[gfxhub] page fault (src_id:0 ring:157 ...)"): it must not read as a ring
# TIMEOUT. P6 2026-10-12: another job's teardown fault at the moment the lock passed refused a pass for 30 min.
fatal() { grep -iE "$klog_fatal" | grep -viE 'page fault' || true; }
discrete_cards() {   # PCI addresses of AMD cards with more than 8 GiB of VRAM
    for dev in /sys/class/drm/card*/device; do
        [ -r "$dev/mem_info_vram_total" ] && [ "$(cat "$dev/vendor")" = 0x1002 ] || continue
        [ "$(cat "$dev/mem_info_vram_total")" -gt $((8 << 30)) ] || continue
        basename "$(readlink -f "$dev")"
    done | sort -u
}
# SPEED_CARDS: the PCI addresses this pass uses, comma-separated (one address for a tp1 pass on that card).
# Unset: every discrete card. Set, the preflight and the post-stop VRAM check look at those cards
# only, and a KFD client counts only if it holds VRAM on one of them (/sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id>), so a
# single-card job on ANOTHER card (kernel suites under that card's own lock) does not block this pass.
cards_used() { if [ -n "${SPEED_CARDS:-}" ]; then echo "$SPEED_CARDS" | tr ',' '\n' | tr 'A-F' 'a-f'; else discrete_cards; fi; }
gpu_id_of() {   # KFD gpu_id of a PCI address (location_id = bus << 8 | dev << 3 | fn)
    local b=$1 bus dev fn loc n
    bus=$((16#$(echo "$b" | cut -d: -f2))); dev=$((16#$(echo "$b" | cut -d: -f3 | cut -d. -f1))); fn=$(echo "$b" | cut -d. -f2)
    loc=$(( (bus << 8) | (dev << 3) | fn ))
    for n in /sys/class/kfd/kfd/topology/nodes/*; do
        if grep -qx "location_id $loc" "$n/properties" 2>/dev/null; then cat "$n/gpu_id"; return 0; fi
    done
    return 0
}
kfd_clients() {   # pids holding a GPU: any KFD client, or with SPEED_CARDS only those with VRAM on those cards
    local p g c
    for p in /sys/class/kfd/kfd/proc/*; do
        [ -d "$p" ] || continue
        if [ -z "${SPEED_CARDS:-}" ]; then basename "$p"; continue; fi
        for c in $(cards_used); do
            g=$(gpu_id_of "$c"); [ -n "$g" ] || continue
            if [ "$(cat "$p/vram_$g" 2>/dev/null || echo 0)" -gt 0 ]; then basename "$p"; break; fi
        done
    done | tr '\n' ' '
    return 0   # this script runs under set -e: a false test as the last command must not end it
}

# ---- quiet host, then the lock (held for this pass only), then the GPU checks
waited=0
while :; do
    while why=$(not_quiet); [ -n "$why" ]; do
        [ "$waited" -lt "$SPEED_QUIET_WAIT_S" ] || die "host not quiet for ${SPEED_QUIET_WAIT_S}s: $(echo $why)" 3
        [ $((waited % 300)) -ne 0 ] || say "waiting for a quiet host: $(echo $why) (load $(cut -d' ' -f1-3 /proc/loadavg))"
        sleep 15; waited=$((waited + 15))
    done
    if [ -n "$SPEED_LOCK" ]; then
        exec 9>"$SPEED_LOCK"; say "waiting for the lock $SPEED_LOCK"; flock 9; say "lock taken"
    fi
    why=$(not_quiet)
    [ -n "$why" ] || break
    [ -z "$SPEED_LOCK" ] || { flock -u 9; say "not quiet after the lock ($(echo $why)): released, waiting again"; }
done
mem_start=$(mem_avail_gib) swap_start=$(swap_used_gib)
say "quiet: load $(cut -d' ' -f1-3 /proc/loadavg), MemAvailable $mem_start GiB, swap used $swap_start GiB, after ${waited}s"

# the previous lock holder's process can still be tearing down for a few seconds after it releases the lock
# (seen 2026-10-12 at three handoffs): wait up to 90 s for KFD clients to leave before refusing
kfd=$(kfd_clients)
for _ in $(seq 1 18); do
    [ -n "$kfd" ] || break
    say "KFD clients present (pids: $kfd) at handoff: waiting 5 s"; sleep 5
    kfd=$(kfd_clients)
done
[ -z "$kfd" ] || die "KFD clients present (pids: $kfd) after 90 s: another process holds a GPU" 3
gpu_containers=""   # recorded, not refused: an idle container with the devices mapped holds no GPU (the
                    # KFD check above and the sampler during the pass see any process that does)
for c in $(docker ps -q); do
    docker inspect -f '{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}' "$c" | grep -q '/dev/kfd' \
        && gpu_containers="$gpu_containers $(docker ps --filter id="$c" --format '{{.Names}}({{.Image}})')"
done
vram=""
for pci in $(cards_used); do
    used=$(( $(cat "/sys/bus/pci/devices/$pci/mem_info_vram_used") >> 20 ))
    vram="$vram $pci=${used}MiB"
    [ "$used" -le "$SPEED_VRAM_MIB" ] || die "$pci holds $used MiB of VRAM (> SPEED_VRAM_MIB $SPEED_VRAM_MIB)" 3
done
[ -n "$vram" ] || die "no discrete AMD card under /sys/class/drm" 3
! curl -s -m 2 -o /dev/null "http://127.0.0.1:$SPEED_PORT/health" || die "something already answers on port $SPEED_PORT" 3
pre_klog=$(journalctl -k --since -30min --no-pager | grep -iE "$klog_pat" | no_mes || true)
[ -z "$(printf '%s\n' "$pre_klog" | fatal)" ] || die "amdgpu errors in the last 30 min: $(printf '%s\n' "$pre_klog" | fatal | tail -2)" 3
pre_faults=$(printf '%s\n' "$pre_klog" | grep -ciE 'page fault' || true)
say "preflight OK: no KFD client, VRAM$vram, kernel log clean (30 min; $pre_faults earlier page-fault line(s)); idle containers with GPU devices:${gpu_containers:- none}"

# ---- a cleanup that always runs: stop the server, the samplers, remove the disk tier's directory
name=radiance-speed-$label-$$
kv=""
samplers=()
stopped=0
stop_server() {
    [ "$stopped" = 0 ] || return 0
    stopped=1
    if docker container inspect "$name" >/dev/null 2>&1; then
        say "stopping $name (SIGTERM, 60 s grace)"
        docker stop -t 60 "$name" >/dev/null || true
        docker logs "$name" > "$pd/server.log" 2>&1 || true
        docker rm "$name" >/dev/null || true
    fi
    for p in "${samplers[@]}"; do kill "$p" 2>/dev/null || true; done
    local w=0 hi
    while [ "$w" -lt 300 ]; do
        hi=0
        for pci in $(cards_used); do
            [ $(( $(cat "/sys/bus/pci/devices/$pci/mem_info_vram_used") >> 20 )) -le "$SPEED_VRAM_MIB" ] || hi=1
        done
        [ "$hi" = 1 ] || break
        sleep 2; w=$((w + 2))
    done
    say "VRAM back under $SPEED_VRAM_MIB MiB after ${w}s"
    kv_bytes=0
    case "$kv" in "$SPEED_KV_PARENT"/kvcache.??????)
        kv_bytes=$(du -sB1 "$kv" | cut -f1); rm -rf -- "$kv"; say "disk tier held $kv_bytes B on disk; removed $kv" ;;
    esac
}
trap 'stop_server; [ -z "$SPEED_QUIET_FILE" ] || rm -f -- "$SPEED_QUIET_FILE"' EXIT
trap 'exit 130' INT TERM
if [ -n "$SPEED_QUIET_FILE" ]; then
    printf '%s %s %s\n' "$label" "$$" "$(date -u +%FT%TZ)" > "$SPEED_QUIET_FILE"; say "quiet file $SPEED_QUIET_FILE written"
fi
mkdir -p "$SPEED_KV_PARENT"
kv=$(mktemp -d "$SPEED_KV_PARENT/kvcache.XXXXXX")

# ---- the command and its provenance
home_args=(-e RADIANCE_HOME=/opt/radiance/share/radiance)
[ -z "$plugins" ] || home_args=(-v "$plugins:/plugins:ro" -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance)
env_args=()
for kv_env in ${SPEED_CONTAINER_ENV:-}; do env_args+=(-e "$kv_env"); done
mount_args=()
for m in ${SPEED_MOUNTS:-}; do [ -f "${m%%:*}" ] || die "SPEED_MOUNTS: no file ${m%%:*}"; mount_args+=(-v "$m:ro"); done
if [ -n "$SPEED_CONFIG" ]; then   # radiance 2.x: the pass dir's copy of the file is what the server reads
    cp -- "$SPEED_CONFIG" "$pd/radiance.yaml"
    server_args=(-v "$pd/radiance.yaml:/etc/radiance/radiance.yaml:ro" "$SPEED_IMAGE" --config /etc/radiance/radiance.yaml)
    settings=$(grep -v '^\s*#' "$pd/radiance.yaml" | grep -v '^    model: ' | tr -s ' \n' ' ' | sed 's/ $//')
else
    # shellcheck disable=SC2206  # the flag strings are one flag or value per word by construction
    server_args=("$SPEED_IMAGE" --model "/models/$(basename "$model")" $SPEED_FLAGS $SPEED_EXTRA_FLAGS
                 --host 0.0.0.0 --port "$SPEED_PORT")   # radiance 1.5.0 removed --prefix-cache-dir (P5g private copy)
    settings="$SPEED_FLAGS $SPEED_EXTRA_FLAGS"
fi
cmd=(docker run -d --name "$name" --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined
     --security-opt label=disable --init --ulimit memlock=-1 -p "127.0.0.1:$SPEED_PORT:$SPEED_PORT"
     -v "$(dirname "$model"):/models:ro" -v "$kv:/kvcache" "${home_args[@]}" "${env_args[@]}" "${mount_args[@]}"
     "${server_args[@]}")
harness=$(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo unknown)
[ -z "$(git -C "$repo" status --porcelain -- tools/gates/speed 2>/dev/null)" ] || harness="$harness+dirty"
{
    printf 'label: %s\nutc_start: %s\nimage: %s %s\n' "$label" "$(date -u +%FT%TZ)" "$SPEED_IMAGE" "$digest"
    printf 'model: %s (%s B)\nplugin_home: %s\nharness: %s\n' "$model" "$(stat -c %s "$model")" "${plugins:-none}" "$harness"
    printf 'radiance_src: %s at %s\n' "$RADIANCE_SRC" "$src_head"
    (cd "$S" && sha256sum ident.sh cstep2.sh fnpf.sh fnconc.sh) | sed 's/^/script_sha256: /'
    printf 'cstep2: %s (SPEED_CSTEP2_DISTINCT=%s) sha256 %s\n' "$cstep2_sh" "$SPEED_CSTEP2_DISTINCT" "$(sha256sum "$cstep2_sh" | cut -c1-64)"
    printf 'host: %s, %s cpus, %s\n' "$(uname -r)" "$(nproc)" "$(grep -E 'MemAvailable|SwapFree' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
    printf 'preflight: no KFD client; VRAM%s; kernel log clean; %s earlier page-fault line(s) in 30 min; idle containers with GPU devices:%s\n' "$vram" "$pre_faults" "${gpu_containers:- none}"
    printf 'load_start: %s\n' "$(cut -d' ' -f1-3 /proc/loadavg)"
    printf 'note: %s\n' "${SPEED_NOTE:-none}"
    for m in ${SPEED_MOUNTS:-}; do printf 'mount: %s sha256 %s\n' "$m" "$(sha256sum "${m%%:*}" | cut -c1-64)"; done
    [ -z "$SPEED_CONFIG" ] || printf 'config: %s (copied to radiance.yaml) sha256 %s\n' "$SPEED_CONFIG" "$(sha256sum "$pd/radiance.yaml" | cut -c1-64)"
    printf 'command: '; printf '%q ' "${cmd[@]}"; printf '\n'
} > "$pd/provenance.txt"

for pci in $(cards_used); do
    python3 "$repo/tools/calib/clocks.py" "$pci" "$pd/clocks-$pci.jsonl" 0.5 2>>"$log" & samplers+=($!)
done
t_start=$(date '+%Y-%m-%d %H:%M:%S'); load_start=$(load1)
say "starting $name"
verdict=valid; reasons=()
if "${cmd[@]}" > "$pd/container.id" 2>>"$log"; then
    cpid=$(docker inspect -f '{{.State.Pid}}' "$name")
    python3 "$here/hostload.py" "$pd/hostload.jsonl" 2 "/sys/fs/cgroup$(sed -n 's/^0:://p' "/proc/$cpid/cgroup")" 2>>"$log" & samplers+=($!)
    if [ -n "$SPEED_MEM_ABORT_GIB" ]; then
        ( while sleep 1; do
              mem=$(mem_avail_gib)
              if gt "$SPEED_MEM_ABORT_GIB" "$mem"; then
                  printf '%s MemAvailable %s GiB < %s GiB\n' "$(date -u +%FT%TZ)" "$mem" "$SPEED_MEM_ABORT_GIB" > "$pd/memory-abort"
                  docker stop -t 5 "$name" > /dev/null 2>&1; exit 0
              fi
          done ) & samplers+=($!)
    fi
else
    verdict=failed; reasons+=("docker run failed (pass.log)")
fi
waited=0
until [ "$verdict" = failed ] || [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$SPEED_PORT/health" || true)" = 200 ]; do
    [ "$(docker container inspect -f '{{.State.Running}}' "$name" 2>/dev/null)" = true ] \
        || { verdict=failed; reasons+=("the server exited before /health answered"); break; }
    [ "$waited" -lt "$SPEED_SERVE_TIMEOUT" ] || { verdict=failed; reasons+=("no /health in ${SPEED_SERVE_TIMEOUT}s"); break; }
    sleep 5; waited=$((waited + 5))
    [ $((waited % 60)) -ne 0 ] || say "  ...loading, ${waited}s"
done

snap() {
    curl -s -m 10 "http://127.0.0.1:$SPEED_PORT/stats" > "$pd/stats-$1.json" || true
    curl -s -m 10 "http://127.0.0.1:$SPEED_PORT/metrics" > "$pd/metrics-$1.txt" || true
}
warm=off warm_s=0 warm_bytes=0 warm_rounds=0
warm_up() {   # see SPEED_WARMUP_MAX_S above; sets warm, warm_s, warm_bytes, warm_rounds
    local cg t0 r0 r1 dt rate start total0
    cg="/sys/fs/cgroup$(sed -n 's/^0:://p' "/proc/$cpid/cgroup")"
    [ -r "$cg/io.stat" ] || { warm="SKIPPED: no io.stat for the server's cgroup"; say "warm-up $warm"; return 0; }
    rd() { awk '{for (i = 2; i <= NF; i++) if ($i ~ /^rbytes=/) s += substr($i, 8)} END {printf "%d\n", s}' "$cg/io.stat"; }
    start=$(date +%s); total0=$(rd)
    while :; do
        t0=$(date +%s); r0=$(rd)
        while [ $(( $(date +%s) - t0 )) -lt 30 ]; do
            alive || { warm="server exited"; say "warm-up: the server exited"; return 0; }
            env P="$SPEED_PORT" N=8000 REPS=1 CORPUS="$pd/fnpf-corpus.txt" sh "$S/fnpf.sh" >> "$pd/steps/warmup.txt" 2>&1 || true
            curl -s -m 300 "http://127.0.0.1:$SPEED_PORT/v1/completions" -H 'Content-Type: application/json' \
                -d '{"prompt": "Write a short story about a lighthouse keeper.", "max_tokens": 128, "temperature": 0}' \
                >> "$pd/steps/warmup.txt" 2>&1 || true
            warm_rounds=$((warm_rounds + 1))
        done
        r1=$(rd); dt=$(( $(date +%s) - t0 )); rate=$(( (r1 - r0) / dt / 1000000 ))
        say "warm-up: server read ${rate} MB/s over ${dt}s ($warm_rounds rounds so far)"
        [ "$rate" -ge "$SPEED_WARMUP_MBS" ] || { warm=warm; break; }
        [ $(( $(date +%s) - start )) -lt "$SPEED_WARMUP_MAX_S" ] || { warm="NOT WARM after ${SPEED_WARMUP_MAX_S}s"; break; }
    done
    warm_s=$(( $(date +%s) - start )); warm_bytes=$(( $(rd) - total0 ))
    say "warm-up $warm after ${warm_s}s, $warm_rounds round(s), server read $warm_bytes B"
}
alive() { [ "$(docker container inspect -f '{{.State.Running}}' "$name" 2>/dev/null)" = true ]; }
step() {   # step <name> <timeout s> <command...>
    local n=$1 to=$2; shift 2
    [ "$verdict" != failed ] || return 0
    local t0 rc=0; t0=$(date +%s.%N)
    say "step $n: $*"
    timeout "$to" "$@" > "$pd/steps/$n.txt" 2>&1 &
    local sp=$!
    while kill -0 "$sp" 2>/dev/null; do   # a server that exits ends the step at once (no polling a dead port)
        if ! alive; then kill "$sp" 2>/dev/null; verdict=failed; reasons+=("the server exited during step $n"); break; fi
        sleep 2
    done
    wait "$sp" || rc=$?
    printf '%s %s %s\n' "$n" "$t0" "$(date +%s.%N)" >> "$pd/windows.txt"
    snap "$n"
    if [ "$rc" -ne 0 ]; then verdict=failed; reasons+=("step $n exited $rc"); tail -5 "$pd/steps/$n.txt" | tee -a "$log"; fi
}

if [ "$verdict" != failed ]; then
    say "ready after ${waited}s"
    [ "$SPEED_WARMUP_MAX_S" -le 0 ] || warm_up
    snap ready
    P=$SPEED_PORT
    # SPEED_STEPS (default all): a space-separated subset of the steps below, e.g. "ident cstep2" for a decode-only
    # pass (~3.5 min instead of ~8: owner decision 2026-10-12 "iterate fast"); SPEED_CSTEP2_LEVELS (default "1 2 4 8").
    # checked_run.py: the step fails unless the server answered every request the script made (header).
    want ident  && step ident    900  env P="$P" python3 "$here/checked_run.py" sh "$S/ident.sh"
    want cstep2 && step cstep2   2400 env P="$P" LEVELS="$SPEED_CSTEP2_LEVELS" MT="$SPEED_CSTEP2_MT" \
                                      python3 "$here/checked_run.py" sh "$cstep2_sh"
    if want accept; then
        for temp in t0 t07; do
            temperature=0 repeat="${SPEED_ACCEPT_REPEAT_FIRST:-20}"
            [ "$temp" != t07 ] || { temperature=0.7; repeat=0; }   # the repeat control means something only at temperature 0
            step "accept-$temp" 10800 python3 "$here/accept.py" --url "http://127.0.0.1:$P" \
                --corpus "$SPEED_ACCEPT_CORPUS" --temperature "$temperature" \
                --max-tokens "${SPEED_ACCEPT_MAX_TOKENS:-256}" --repeat-first "$repeat" --conc "${SPEED_ACCEPT_CONC:-8}" \
                --out "$pd/steps/accept-$temp.jsonl"
        done
    fi
    want prefill || { SKIP_PREFILL=1; }
    [ -n "${SKIP_PREFILL:-}" ] || step fnpf-8k  1800 env P="$P" N=8000 CORPUS="$pd/fnpf-corpus.txt" sh "$S/fnpf.sh"
    [ -n "${SKIP_PREFILL:-}" ] || step fnpf-24k 1800 env P="$P" N=24000 CORPUS="$pd/fnpf-corpus.txt" sh "$S/fnpf.sh"
    [ -n "${SKIP_PREFILL:-}" ] || step fnconc   1800 env P="$P" C=4 DEC=300 PROMPT=24000 sh "$S/fnconc.sh"
    [ -n "${SKIP_PREFILL:-}" ] || step ttft-c1  900  python3 "$here/ttft.py" --url "http://127.0.0.1:$P" --corpus "$pd/fnpf-corpus.txt" \
                       --tokens "$SPEED_TTFT_TOKENS" --conc 1 --warmup 6 --reps 9 --out "$pd/steps/ttft-c1.json"
    [ -n "${SKIP_PREFILL:-}" ] || step ttft-c8  900  python3 "$here/ttft.py" --url "http://127.0.0.1:$P" --corpus "$pd/fnpf-corpus.txt" \
                       --tokens "$SPEED_TTFT_TOKENS" --conc 8 --warmup 1 --reps 4 --out "$pd/steps/ttft-c8.json"
    # shellcheck disable=SC2086  # SPEED_CONTRACT_ARGS is one argument per word by construction
    want contract && step contract 14400 sh -c 'mkdir -p "$0"; "$@"; rc=$?; echo "$rc" > "$0/rc"
                                                   case $rc in 0|1|3) exit 0 ;; esac; exit "$rc"' \
                         "$pd/contract" "$SPEED_CONTRACT_BIN" run --url "http://127.0.0.1:$P" \
                         --model "${SPEED_CONTRACT_MODEL:-m}" --contract "$SPEED_CONTRACT" --out "$pd/contract" \
                         ${SPEED_CONTRACT_ARGS:-}
fi
t_end=$(date '+%Y-%m-%d %H:%M:%S'); load_end=$(load1); mem_end=$(mem_avail_gib); swap_end=$(swap_used_gib)
sha256sum "$pd/fnpf-corpus.txt" /dev/shm/fnconc-corpus.txt 2>/dev/null | sed 's/^/corpus_sha256: /' >> "$pd/provenance.txt" || true

# over the measurement: the mean CPU everything but the server used (cores), and the most processes
# outside the server that held the GPU in any 2 s sample
read -r foreign kfd_foreign < <(python3 -c '
import json, sys
t0, t1 = (float(x) for x in sys.argv[2:4])
r = [r for r in map(json.loads, open(sys.argv[1])) if "foreign_cores" in r and t0 <= r["t"] <= t1]
print(round(sum(x["foreign_cores"] for x in r) / len(r), 2) if r else "nan", max((x["kfd_foreign"] for x in r), default="nan"))
' "$pd/hostload.jsonl" "$(date -d "$t_start" +%s)" "$(date -d "$t_end" +%s)" 2>/dev/null || echo nan nan)

all_hits=$(journalctl -k --since "$t_start" --until "$t_end" --no-pager | grep -iE "$klog_pat" || true)
hits=$(printf '%s\n' "$all_hits" | no_mes | grep . || true)
mes_hits=$(printf '%s\n' "$all_hits" | grep 'MES' || true)
[ -z "$mes_hits" ] || say "amdgpu MES line(s) during the measurement (recoverable, recorded, not invalidating): $(printf '%s' "$mes_hits" | tr '\n' '|')"
if [ -f "$pd/memory-abort" ]; then
    verdict=invalid; reasons+=("memory: $(cat "$pd/memory-abort"); the server was stopped by the in-pass watchdog")
fi
if [ "$verdict" != failed ] && [ -n "$hits" ]; then
    verdict=invalid; reasons+=("amdgpu kernel-log lines during the measurement: $(printf '%s' "$hits" | head -3 | tr '\n' '|')")
fi
if [ "$verdict" = valid ]; then
    [ "$kfd_foreign" = 0 ] || { verdict=contaminated; reasons+=("another GPU client during the measurement (up to $kfd_foreign process(es) outside the server)"); }
fi

stop_server
stop_hits=$(journalctl -k --since "$t_end" --no-pager | grep -iE "$klog_pat" | no_mes || true)
stop_faults=$(printf '%s\n' "$stop_hits" | grep -ciE 'page fault' || true)
stop_fatal=$(printf '%s\n' "$stop_hits" | fatal)

levels_run=""
! want cstep2 || levels_run=$SPEED_CSTEP2_LEVELS
jq -n --arg label "$label" --arg verdict "$verdict" --arg image "$SPEED_IMAGE" --arg digest "$digest" \
      --arg model "$model" --arg plugins "${plugins:-}" --arg flags "$settings" --arg levels "$levels_run" \
      --arg harness "$harness" --arg t_start "$t_start" --arg t_end "$t_end" \
      --arg load_start "$load_start" --arg load_end "$load_end" --arg foreign "$foreign" --arg kfd "$kfd_foreign" \
      --arg max_load "$SPEED_MAX_LOAD" --arg kv_bytes "${kv_bytes:-0}" --arg ttft_tokens "$SPEED_TTFT_TOKENS" \
      --arg stop_faults "$stop_faults" --arg stop_fatal "$stop_fatal" \
      --arg note "$SPEED_NOTE" --arg warm "$warm" --arg warm_s "$warm_s" --arg warm_bytes "$warm_bytes" --arg warm_rounds "$warm_rounds" \
      --arg mes_lines "$mes_hits" --arg mem_start "$mem_start" --arg mem_end "$mem_end" --arg swap_start "$swap_start" --arg swap_end "$swap_end" \
      --args '{label: $label, verdict: $verdict, reasons: $ARGS.positional, image: $image, digest: $digest,
               model: $model, plugin_home: $plugins, flags: $flags, harness: $harness,
               cstep2_levels: ($levels | split(" ") | map(select(. != "") | tonumber)),
               t_start_local: $t_start, t_end_local: $t_end, load_start: ($load_start|tonumber),
               load_end: ($load_end|tonumber), foreign_cores_mean: $foreign, kfd_foreign_max: $kfd,
               max_load: ($max_load|tonumber),
               disk_tier_bytes: ($kv_bytes|tonumber), ttft_tokens: ($ttft_tokens|tonumber),
               page_faults_at_stop: ($stop_faults|tonumber), kernel_errors_at_stop: $stop_fatal,
               mem_available_gib_start: ($mem_start|tonumber), mem_available_gib_end_server_up: ($mem_end|tonumber),
               swap_used_gib_start: ($swap_start|tonumber), swap_used_gib_end: ($swap_end|tonumber),
               mes_lines: $mes_lines, note: $note, warmup: $warm, warmup_s: ($warm_s|tonumber),
               warmup_server_read_bytes: ($warm_bytes|tonumber), warmup_rounds: ($warm_rounds|tonumber)}' \
      "${reasons[@]+"${reasons[@]}"}" > "$pd/pass.json"
say "verdict $verdict${reasons[*]+: ${reasons[*]}}; load $load_start -> $load_end, non-server CPU $foreign cores; $stop_faults page-fault line(s) at stop"
[ -z "$stop_fatal" ] || { say "amdgpu errors while the server stopped -- stop all GPU work: $stop_fatal"; exit 6; }
case $verdict in valid) exit 0 ;; failed) exit 1 ;; contaminated) exit 4 ;; invalid) exit 5 ;; esac
