"""gpu-lab for radiance (v0): one speed pass, a quick A/B, a KL score and a comparison, for any radiance release,
under one GPU-hygiene wrapper. Knows radiance, not any plugin or model: the model, the plugin home and any extra
flags are arguments.

    gpu-lab speed   --release 1.7.0 --model M.rad (--profile P | --flags "...") [--home DIR] --label L
                    [--mode full|mtp|accept] [--extra "..."]
    gpu-lab ab      --release 1.7.0 --profile P --mode full|mtp|accept --arm NAME=M.rad[@HOME] [--arm ...]
                    [--extra NAME="..."]
    gpu-lab kl      --release 1.7.0 --model M.rad (--profile P | --flags "...") [--home DIR] --ref NAME --label L
                    [--extra "..."]
    gpu-lab contract --release 2.1.0 --model M.rad (--profile P | --flags "...") --contract fast|full|soak|FILE
                    --label L [--spec-depth N] [--only CHECK ...] [--config config.json --compute-dtype D
                    [--bits CLASS=N ...]] [--home DIR]          (2.x: every pass the tier needs, merged)
    gpu-lab kernels --release 2.1.0 --model M.rad --contract fast|full|FILE --label L --env ROCR_VISIBLE_DEVICES=N
                    [--spec-depth N] [--max-seqs N] [--tp N] [--kv-cache-dtype bf16|i8] [--overlay DIR]
                    [--home DIR]
    gpu-lab compare RUN RUN [RUN...]      (speed pass dirs, or KL .json reports)

THE SERVING CONTRACT (contract/README.md). `contract` serves the model exactly as `speed` does (same harness, locks,
hygiene and kernel-log verdict) and runs the engine layer, bin/gpu-lab-contract, as the pass's only step, against
contract/contracts/<NAME>.yaml or a file. On a 2.x release it is one command per tier: every server variant the
contract needs, configured and checked before any lock, in one GPU session -- the main pass <label>; <label>-kv
(preemption alone, with SMALL_KV_TOKENS of KV, sized from the main pass) when the contract has a preemption
section; <label>-spec<N> (spec and decode at num-speculative-tokens N; the main pass then runs at 0) with
--spec-depth N; <label>-soak (soak.yaml) after a full contract -- and the exit is their merged verdict,
<label>/contract/merged.json. --only narrows every pass to those checks. A 1.x release runs one pass as given. With
--config (the model's HF config.json) and --compute-dtype the decode, context and prefill cells are judged against
SOL floors from the machine config's measured ceilings; without them those cells are skipped and the verdict can
only be incomplete.
`kernels` runs rad-kbench from the release image on ONE card (--env must select it; never the display card) at the
contract's batch sizes, through radiance/kernel_contract.py. Both exit 0 pass, 1 fail, 3 incomplete; a pass that is
not valid exits as `speed` does.

Every command accepts --dry-run (print what would run, take nothing). For radiance 2.x, P is FLEET:ENTRY (below).

The server flags are never a default: --profile P takes the production command of the release's own
deploy/compose/<P>.yaml (the KL pass drops what radiance's KL mode refuses), --flags gives them whole. A profile the
release does not have is refused by name, with the ones it has, before any lock is taken.

RADIANCE 2.x (releases.json "yaml_config_only") takes its settings only from a YAML file (`radiance --config FILE`;
any other flag exits 2). There a profile is a fleet entry, --profile FLEET:ENTRY: models.ENTRY of the release's
deploy/compose/FLEET.radiance.yaml with the file's defaults: under it and its memory: block (owner decision 2026-11-17). Each
run gets ONE dict of settings -- the profile (or --flags converted), then the mode's, then --extra, a later key
replacing an earlier one (radiance refuses a key given twice, so the merge is gpu-lab's) -- written as a one-model
file: entry `m` with alias `q` (the names radiance's ident.sh and cstep2.sh ask for; 2.x answers 404 to a model id
the file does not name), server host/port from the harness, memory from the profile unless overridden. Flags become
keys: the name without its dashes, a switch `true`, a repeated list flag a list, -v/-vv server.log. A setting the
release no longer has (releases.json "removed_flags") is refused by name, and the file is run through the release
image's own `radiance --config FILE --check` before any lock is taken or service stopped.

Facts about THIS machine (cards, lock files in their order, services to stop, VRAM allowance, RAM floor, where
results go, the radiance clone, KL reference records) live in the machine config, $GPU_LAB_MACHINE or
~/.config/gpu-lab/machine.json (machine.example.json says what each key is). Facts about a RELEASE come from the
release's own source tree: its commit (releases.json, checked against the clone) and its production flags (the
release's deploy/compose/<profile>.yaml). Tiers: everything here is the QUICK tier (one pass per arm); claim-grade
measurement (rounds, reversed order, paired statistics) is not in v0 -- use labbook on top.

Traps the wrapped harness already enforces and names in its header (radiance/harness/tools/gates/speed/run_pass.sh):
identical prompts (distinct prompts are ON here), stalled or split cstep2 windows (flagged with *), a KFD client still
tearing down at lock handoff (waited for), VRAM squatters, the amdgpu kernel log.
"""
import argparse
import contextlib
import datetime
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN_PASS = HERE / "harness/tools/gates/speed/run_pass.sh"
SUMMARIZE = HERE / "harness/tools/gates/speed/summarize.py"
KLD_SCORE = HERE / "kld/kld_score.sh"
ROWS_COMPARE = HERE / "kld/rows_compare.py"
CONTRACT_BIN = HERE.parent / "bin/gpu-lab-contract"
CONTRACTS = HERE.parent / "contract/contracts"
KERNEL_CONTRACT = HERE / "kernel_contract.py"
METRICS_MAP = HERE / "metrics-map.json"   # radiance's names for the engine counters the contract reads
MODES = {  # the quick tier's pass shapes
    "full": dict(steps="all", levels="1 2 3 4 8", mt="1500", extra="--num-speculative-tokens 0"),
    "mtp": dict(steps="ident cstep2", levels="1 8 16", mt="3000", extra="--max-num-seqs 16"),
    "accept": dict(steps="accept", levels="1", mt="256", extra="--max-num-seqs 16"),
    "ident": dict(steps="ident", levels="1", mt="100", extra=""),   # output identity only (6 hashes), no timing
    "contract": dict(steps="contract", levels="1", mt="100", extra=""),   # gpu-lab contract: the serving contract
}
NOT_IN_KL = ("--num-speculative-tokens", "--prefix-cache-mib", "--prefix-cache-host-mib", "--prefix-cache-disk-mib",
             "--prefix-cache-dir", "--prefix-cache-ttl")   # refused or forced off by radiance's KL mode
NOT_FLAGS = ("--model", "--host", "--port", "--api-key", "--api-key-env")   # set per run, never from a compose file
NOT_IN_KL_KEYS = tuple(f[2:] for f in NOT_IN_KL) + ("disk-tier",)   # 2.x: the same, as keys (and the disk tier)

# ---- radiance 2.x configuration files (core/fleet/config.cpp at v2.1.0)
PORT = 8100                                    # the harness's port (run_pass.sh SPEED_PORT), published on 127.0.0.1
CONFIG_PATH = "/etc/radiance/radiance.yaml"    # where the harnesses mount the file, as the release's compose files do
SERVER_KEYS = ("host", "port", "api-key", "api-key-env", "allow-host", "trusted-proxy", "http-threads",
               "read-timeout", "write-timeout", "keep-alive-timeout", "max-body-mib", "retry-after", "no-cors", "live",
               "radiance-home", "kernels", "download-dir", "proceed-with-incompatible-configuration",
               "debug-accept-reference-kernels", "log")   # kServerKeys, plus log: the keys under server:
MEMORY_KEYS = ("gpu-headroom-mib", "gpu-memory-mib", "host-headroom-mib", "host-mib", "disk-tier")   # under memory:
CARD_PAIR = ("gpu-headroom-mib", "gpu-memory-mib")   # a model stating either half replaces the memory level's pair
LIST_KEYS = ("lora", "allow-host", "trusted-proxy")   # a repeated flag; a YAML list
# What a run sets itself (the model file, where it listens, the KL record and report), never a profile's or a flag's.
RUN_KEYS = tuple(f[2:] for f in NOT_FLAGS) + ("kld-record", "kld-ref", "kld-out", "aliases")
# A fleet entry's fleet keys that say how it shares cards with other models; a one-model run shares with none, and a
# ttl would park the model between two steps of a pass.
FLEET_ONLY = ("aliases", "priority", "pin", "ttl")
# The -kv pass's KV. The preemption check sizes 8 prompts to overflow it while decoding, so this sets their length:
# ~2K tokens of KV gives prompts of a few hundred tokens. Long prompts confound the check: on 2026-11-18 (radiance
# 2.1.0, 27B) 4,468-token prompts differed from alone by up to 0.89 nats with ONE preemption, batch variance at long
# context (invariance: 0.21 at 2,000 tokens, under 0.05 at 64), so a broken recompute could not be told from it.
SMALL_KV_TOKENS = 2048
# radiance gives its KV cache whatever VRAM is left once everything else is placed, so the -kv pass moves the main
# pass's card reserve by the KV bytes the main pass measured beyond this. A cap computed from the model's size cannot
# know what a card already holds: on 2026-11-18 the display card's 1.95 GiB of desktop left such a cap 0 B of KV.
RADIANCE_HEADROOM_MIB = 96   # radiance 2.x's gpu-headroom-mib when nothing states one (radiance --help)
KV_BYTES, KV_TOKENS = "radiance:kv_cache_max_bytes", "radiance:kv_cache_max_tokens"   # one card / in all
KV_SLACK_MIB = 16   # over fixed_kv_costs, which radiance prints to 0.01 GiB (5 MiB of rounding an item); 64 MiB
                    # added ~4,000 tokens of 16.5 KB on the 27B, twice the whole SMALL_KV_TOKENS
STUCK_EXIT = "60s"   # 2.1.0's default, stated: a stuck card ends the server, so the pass fails at once, not at a timeout
KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def max_tokens(text):
    """--mt: a whole number of decode tokens a request, 16..20000."""
    n = int(text)
    if not 16 <= n <= 20000:
        raise argparse.ArgumentTypeError(f"--mt {n}: must be 16..20000")
    return n


def positive_int(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


class Refused(Exception):
    pass


def machine_file(path=None):
    return Path(path or os.environ.get("GPU_LAB_MACHINE") or Path.home() / ".config/gpu-lab/machine.json")


def load_machine(path=None):
    p = machine_file(path)
    if not p.is_file():
        raise Refused(f"no machine config at {p} (copy radiance/machine.example.json there and fill it in)")
    m = json.loads(p.read_text())
    for key in ("locks", "stop_user_services", "vram_idle_mib", "min_mem_gib", "results", "radiance_clone"):
        if key not in m:
            raise Refused(f"machine config {p} lacks '{key}'")
    return m


def release(tag):
    table = json.loads((HERE / "releases.json").read_text())
    if tag not in table:
        raise Refused(f"radiance {tag} is not in releases.json (known: {', '.join(sorted(table))})")
    return table[tag]


def source_tree(machine, tag, commit, dry):
    """A checkout of the release (radiance's own scripts and compose files), one detached worktree per tag."""
    tree = Path(machine["results"]) / "src" / tag
    if dry or (tree / ".git").exists():
        return tree
    clone = Path(machine["radiance_clone"])
    subprocess.run(["git", "-C", str(clone), "fetch", "-q", "--tags", "origin"], check=False)
    subprocess.run(["git", "-C", str(clone), "worktree", "add", "--detach", str(tree), commit], check=True,
                   capture_output=True)
    return tree


def compose_flags(text):
    """The `command: >` block of a radiance compose file, minus what a run sets itself."""
    lines, inside = [], False
    for line in text.splitlines():
        if line.strip().startswith("command:"):
            inside = True
            continue
        if inside:
            if line.strip() and not line.startswith(" " * 6):
                break
            lines.append(line.strip())
    # a compose variable (${PORT:-8000}, ${KEY:?a message with spaces}) is one value whatever its text
    words = shlex.split(re.sub(r"\$\{[^}]*\}", "COMPOSE_VAR", " ".join(lines)))
    out, skip = [], False
    for w in words:
        if skip:
            skip = False
            continue
        if w in NOT_FLAGS:
            skip = True
            continue
        out.append(w)
    if not out:
        raise Refused("no command flags found in the compose file")
    return out


def release_flags(tree, profile, dry):
    f = tree / "deploy/compose" / f"{profile}.yaml"
    if f.is_file():
        return compose_flags(f.read_text())
    if dry and not tree.is_dir():   # a dry run does not check the release out
        return [f"<the flags of {f}>"]
    known = sorted(p.stem for p in (tree / "deploy/compose").glob("*.yaml"))
    raise Refused(f"the release has no compose profile '{profile}' ({f}); it has: {', '.join(known) or 'none'}")


def production_flags(machine, tag, profile, flags, dry):
    """The server flags of a run, resolved before any lock is taken: --flags as given, else the release profile's."""
    rel = release(tag)
    if flags is not None:
        return shlex.split(flags)
    return release_flags(source_tree(machine, tag, rel["commit"], dry), profile, dry)


def drop_flags(words, names):
    out, skip = [], False
    for w in words:
        if skip:
            skip = False
        elif w in names:
            skip = True
        else:
            out.append(w)
    return out


# ------------------------------------------------------------------ radiance 2.x: one-model YAML configurations


def _uncomment(line):
    """The line without its comment: a # at the start or after a blank, outside a quoted scalar (one that opens where
    a key or value starts)."""
    quote, escaped = None, False
    for i, ch in enumerate(line):
        if quote:
            if escaped:
                escaped = False
            elif ch == "\\" and quote == '"':
                escaped = True
            elif ch == quote:
                quote = None
        elif ch in "\"'" and line[:i].rstrip()[-1:] in ("", ":", "-", "[", ","):
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i]
    return line


def _scalar(text, where):
    t = text.strip()
    if t[:1] == '"':
        try:
            return json.loads(t)   # a double-quoted YAML scalar with JSON's escapes; anything else is refused
        except ValueError:
            raise Refused(f"{where}: cannot read the quoted value {t}") from None
    if t[:1] == "'":
        if len(t) < 2 or not t.endswith("'"):
            raise Refused(f"{where}: cannot read the quoted value {t}")
        return t[1:-1].replace("''", "'")
    if t[:1] == "[" and t.endswith("]"):
        inner = t[1:-1].strip()
        return [_scalar(x, where) for x in re.findall(r'"(?:[^"\\]|\\.)*"|\'[^\']*\'|[^,]+', inner)] if inner else []
    if not t or t[:1] in "&*!|>{[%@`" or t.startswith("<<") or ": " in t:
        raise Refused(f"{where}: '{t}' is YAML gpu-lab does not read (anchors, aliases, tags, flow mappings, block "
                      "scalars); write the value plainly")
    return {"true": True, "false": False}.get(t, t)


def read_yaml(text, origin):
    """The YAML of a radiance fleet file, read without a YAML library: block mappings nested by indentation, plain or
    quoted scalars (`true`/`false` become booleans; everything else stays its text, as radiance keeps it) and lists
    of scalars (`- x` lines or `[a, b]`). Anything else -- anchors, aliases, merge keys, tags, flow mappings, block
    scalars, tabs, a key with no value -- is refused with its line, as is a key given twice (radiance refuses that)."""
    root = {}
    stack = [(0, root)]   # (the indent of its lines, the mapping or list)
    pending = None        # (indent, mapping, key, where) of a "key:" whose value is the block below it
    for n, raw in enumerate(text.splitlines(), 1):
        line = _uncomment(raw).rstrip()
        if not line.strip():
            continue
        where = f"{origin}:{n}"
        s = line.lstrip(" ")
        indent = len(line) - len(s)
        if s.startswith("\t"):
            raise Refused(f"{where}: a tab in the indentation")
        item = s == "-" or s.startswith("- ")
        if pending:
            p_indent, p_map, p_key, _ = pending
            if indent > p_indent or (indent == p_indent and item):
                p_map[p_key] = [] if item else {}
                stack.append((indent, p_map[p_key]))
            else:
                raise Refused(f"{pending[3]}: {p_key} has no value")
            pending = None
        while indent < stack[-1][0] or (indent == stack[-1][0] and isinstance(stack[-1][1], list) and not item):
            stack.pop()
        if indent != stack[-1][0]:
            raise Refused(f"{where}: the indentation does not match the lines above")
        node = stack[-1][1]
        if isinstance(node, list):
            node.append(_scalar(s[1:], where))
            continue
        m = re.match(r"""^("[^"]*"|'[^']*'|[^\s"'#:-][^:]*?)\s*:(?:\s+(.*))?$""", s)
        if item or not m:
            raise Refused(f"{where}: '{s}' is not a 'key: value' line")
        key = m.group(1).strip("\"'")
        if key in node:
            raise Refused(f"{where}: {key} is given twice")
        if m.group(2) is None:
            node[key] = None
            pending = (indent, node, key, where)
        else:
            node[key] = _scalar(m.group(2), where)
    if pending:
        raise Refused(f"{pending[3]}: {pending[2]} has no value")
    return root


def fleet_profile(tree, profile, dry):
    """--profile FLEET:ENTRY of a 2.x release: models.ENTRY of deploy/compose/FLEET.radiance.yaml merged over the
    file's defaults:, over its memory: block (whose card pair goes when the entry states half of it, as radiance
    does), without what a one-model run sets itself (RUN_KEYS, FLEET_ONLY)."""
    fleet, sep, entry = profile.partition(":")
    if not sep or not KEY.match(fleet) or not entry:
        raise Refused(f"radiance 2.x profiles are FLEET:ENTRY (an entry of the release's deploy/compose/"
                      f"FLEET.radiance.yaml, e.g. tp1:ENTRY), not '{profile}'")
    f = tree / "deploy/compose" / f"{fleet}.radiance.yaml"
    if not f.is_file():
        if dry and not tree.is_dir():   # a dry run does not check the release out
            print(f"# would read models.{entry} of {f}")
            return {}
        known = sorted(p.name[:-len(".radiance.yaml")] for p in (tree / "deploy/compose").glob("*.radiance.yaml"))
        raise Refused(f"the release has no fleet '{fleet}' ({f}); it has: {', '.join(known) or 'none'}")
    doc = read_yaml(f.read_text(), str(f))
    models = doc.get("models")
    if not isinstance(models, dict) or not isinstance(models.get(entry), dict):
        raise Refused(f"{f} has no entry models.{entry}; it has: "
                      f"{', '.join(models) if isinstance(models, dict) else 'none'}")
    for level in ("defaults", "memory"):
        if not isinstance(doc.get(level) or {}, dict):
            raise Refused(f"{f}: {level} is not a mapping")
    keys = {**(doc.get("defaults") or {}), **models[entry]}
    memory = {k: v for k, v in (doc.get("memory") or {}).items() if k not in CARD_PAIR or not set(CARD_PAIR) & set(keys)}
    return {k: v for k, v in {**memory, **keys}.items() if k not in RUN_KEYS + FLEET_ONLY}


def merged(base, over):
    """over's keys replace base's, block by block: --flex.kv.max-tokens keeps the other keys under flex.kv."""
    out = dict(base)
    for k, v in over.items():
        out[k] = merged(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def flag_keys(words, rel, tag, what):
    """Flags as 2.x keys: --name VALUE is name: VALUE (also --name=VALUE), a switch name: true, a repeated list flag
    (LIST_KEYS) a list, -v / -vv server.log debug / trace, a dotted name a nested model key (--flex.kv.max-tokens N
    is flex: {kv: {max-tokens: N}}, merged with the other keys under flex). Refused by name: a setting the release
    no longer has, one a run sets itself, a dotted server or memory key, a word that is not a flag."""
    out, i = {}, 0
    while i < len(words):
        w = words[i]
        i += 1
        if w in ("-v", "-vv"):
            out["log"] = "debug" if w == "-v" else "trace"
            continue
        name, eq, value = w[2:].partition("=")
        parts = name.split(".")
        if not w.startswith("--") or not KEY.match(name) or "" in parts:
            raise Refused(f"{what}: '{w}' is not a flag (radiance 2.x keys are flag names without the dashes)")
        if f"--{name}" in rel.get("removed_flags", ()):
            raise Refused(f"{what}: --{name} is gone in radiance {tag} (releases.json removed_flags); drop it")
        if name == "served-model-name":
            raise Refused(f"{what}: --served-model-name is no key in radiance 2.x: gpu-lab names the model m, alias q")
        if parts[0] in RUN_KEYS:
            raise Refused(f"{what}: --{name}: {parts[0]} is set by gpu-lab for every run")
        if len(parts) > 1 and parts[0] in SERVER_KEYS + MEMORY_KEYS:
            raise Refused(f"{what}: --{name}: {parts[0]} is a server or memory key, which has no keys under it")
        if not eq:
            value = True
            if i < len(words) and not words[i].startswith("--") and words[i] not in ("-v", "-vv"):
                value, i = words[i], i + 1
        if name in LIST_KEYS:
            out.setdefault(name, []).append(value)
        else:
            for part in reversed(parts[1:]):
                value = {part: value}
            out = merged(out, {parts[0]: value})
    return out


def _yaml_scalar(v):
    """Plain when YAML reads it back as the same text (radiance's own rule, fleet/config.cpp), double-quoted else."""
    if isinstance(v, bool):
        return "true" if v else "false"
    v = str(v)
    plain = re.match(r"^[A-Za-z0-9_./+=][A-Za-z0-9_./+=-]*$", v) and v not in ("true", "false", "null")
    return v if plain else json.dumps(v)


def _yaml_block(d, indent):
    lines = []
    for k, v in d.items():
        if isinstance(v, dict):
            lines += [f"{' ' * indent}{k}:"] + _yaml_block(v, indent + 2)
        elif isinstance(v, list):
            lines.append(f"{' ' * indent}{k}: [{', '.join(_yaml_scalar(x) for x in v)}]")
        elif v is None:
            raise Refused(f"{k} has no value")
        else:
            lines.append(f"{' ' * indent}{k}: {_yaml_scalar(v)}")
    return lines


def config_text(keys, rel, note):
    """One-model 2.x configuration from one dict of keys, each under its level: server, memory, models.m."""
    server = {k: v for k, v in keys.items() if k in SERVER_KEYS}
    memory = {k: v for k, v in keys.items() if k in MEMORY_KEYS}
    model = {"aliases": ["q"], **{k: v for k, v in keys.items() if k not in SERVER_KEYS + MEMORY_KEYS}}
    lines = [f"# gpu-lab: {note}", "# one model, m (alias q: radiance's ident.sh asks for m, cstep2.sh for q)"]
    for level, d in (("server", server), ("memory", memory),
                     ("scheduler", {"stuck-exit": STUCK_EXIT} if rel.get("stuck_exit") else {})):
        if d:
            lines += [f"{level}:"] + _yaml_block(d, 2)
    return "\n".join(lines + ["models:", "  m:"] + _yaml_block(model, 4)) + "\n"


def run_keys(base, layers, rel, tag):
    """The one dict of a run: the profile's keys, then each layer of flags (mode, then --extra), later replacing (a
    nested key replaces only itself)."""
    keys = dict(base)
    for what, text in layers:
        keys = merged(keys, flag_keys(shlex.split(text), rel, tag, what))
    return keys


def profile_keys(machine, tag, profile, flags, dry):
    """What a 2.x run starts from, resolved before any lock is taken: --flags converted, else the fleet entry."""
    rel = release(tag)
    if flags is not None:
        return flag_keys(shlex.split(flags), rel, tag, "--flags")
    return fleet_profile(source_tree(machine, tag, rel["commit"], dry), profile, dry)


def home_mounts(home):
    """The plugin home, as both harnesses mount it: searched before the image's own."""
    if not home:
        return ["-e", "RADIANCE_HOME=/opt/radiance/share/radiance"]
    return ["-v", f"{os.path.realpath(home)}:/plugins:ro", "-e", "RADIANCE_HOME=/plugins:/opt/radiance/share/radiance"]


def check_config(tag, path, text, mounts, dry):
    """`radiance --config FILE --check` in the release image (serves nothing, no card: run before any lock)."""
    rel = release(tag)
    cmd = ["docker", "run", "--rm", "--pull", "never", "--network", "none", "--security-opt", "label=disable",
           "-v", f"{path}:{CONFIG_PATH}:ro"] + mounts + [rel["image"], "--config", CONFIG_PATH, "--check"]
    if dry:
        print(f"# would write {path}:\n{text}# would check it: {shlex.join(cmd)}")
        return
    path.write_text(text)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        raise Refused(f"radiance {tag} --check of {path.name} did not finish in 600 s") from None
    except OSError as e:
        raise Refused(f"cannot run docker for radiance {tag} --check: {e}") from None
    if r.returncode != 0:
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-12:])
        raise Refused(f"radiance {tag} --check refused the configuration (exit {r.returncode}):\n{tail}\n--- the file:\n"
                      f"{text}")


def yaml_config(tag, base, layers, model, home, label, tmp, dry, kl=None, overlay=()):
    """The checked one-model configuration of one run, the file the harness mounts at CONFIG_PATH. A speed run
    listens where run_pass.sh publishes; a KL run (kl = (reference dir, report path), as kld_score.sh mounts them)
    gets the kld keys, no speculation and no prefix cache (radiance's KL mode refuses the one, forces off the other)."""
    rel = release(tag)
    if not re.match(r"^[A-Za-z0-9._-]+$", label):   # run_pass.sh's own rule; the file is named after it
        raise Refused(f"label must be [A-Za-z0-9._-]+, not {label!r}")
    model = os.path.realpath(model)
    if not dry and not Path(model).is_file():
        raise Refused(f"no model file {model}")
    keys = run_keys(base, layers, rel, tag)
    # overlay: a patched build's files over the release image (kernel_overlay), so its own --check reads the file
    mounts = ["-v", f"{os.path.dirname(model)}:/models:ro"] + home_mounts(home) + list(overlay)
    if kl is None:
        keys = {"host": "0.0.0.0", "port": str(PORT), **keys}
        if "disk-tier" in keys:
            keys["disk-tier"] = "/kvcache"   # the fresh directory run_pass.sh mounts for each pass
        what = "speed"
    else:
        ref, out = kl
        keys = {k: v for k, v in keys.items() if k not in NOT_IN_KL_KEYS}
        keys.update({"num-speculative-tokens": "0", "kld-ref": "/data/ref", "kld-out": f"/data/out/{out.name}"})
        mounts += ["-v", f"{ref}:/data/ref:ro", "-v", f"{out.parent}:/data/out"]
        if not dry:
            out.parent.mkdir(parents=True, exist_ok=True)
        what = "KL"
    keys = {"model": f"/models/{os.path.basename(model)}", **keys}
    text = config_text(keys, rel, f"radiance {tag}, the {what} run {label}; radiance --config reads it")
    path = Path(tmp or tempfile.gettempdir()) / f"{label}.radiance.yaml"
    check_config(tag, path, text, mounts, dry)
    return path


@contextlib.contextmanager
def gpu_session(machine, dry):
    """Every lock in the configured order, those of the configured user services that are running stopped, and on
    the way out started again -- only those this session stopped (a service that was off stays off)."""
    if dry:
        print(f"# would take locks {machine['locks']} and stop those of {machine['stop_user_services']} running")
        yield
        return
    held, stopped = [], []
    try:
        for lock in machine["locks"]:
            fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o644)
            print(f"gpu-lab: waiting for {lock}", file=sys.stderr)
            fcntl.flock(fd, fcntl.LOCK_EX)
            held.append(fd)
        for svc in machine["stop_user_services"]:
            if subprocess.run(["systemctl", "--user", "is-active", "--quiet", svc], check=False).returncode == 0:
                subprocess.run(["systemctl", "--user", "stop", svc], check=False)
                stopped.append(svc)
        yield
    finally:
        for svc in stopped:
            subprocess.run(["systemctl", "--user", "start", svc], check=False)
        for fd in reversed(held):
            os.close(fd)


def run(cmd, env, dry):
    if dry:
        print(" ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items())), shlex.join(cmd))
        return 0
    return subprocess.run(cmd, env={**os.environ, **env}).returncode


def day_dir(machine):
    d = Path(machine["results"]) / datetime.date.today().strftime("%Y%m%d")
    return d


def speed_pass(machine, tag, model, home, label, mode, extra, dry, flags, env=(), mt=None, config=None, contract=None,
               overlay=()):
    """One run_pass.sh pass: with the flags (1.x), or with the checked one-model configuration (2.x: config, which
    already holds the mode's settings and the extra ones)."""
    if mode == "accept" and not machine.get("accept_corpus"):
        raise Refused("mode accept requires machine config key accept_corpus")
    rel = release(tag)
    tree = source_tree(machine, tag, rel["commit"], dry)
    m = MODES[mode]
    env = {"RADIANCE_PIN": f"{tag} {rel['commit']}", "RADIANCE_SRC": str(tree), "SPEED_IMAGE": rel["image"],
           "SPEED_FLAGS": " ".join(flags), "SPEED_EXTRA_FLAGS": f"{m['extra']} {extra}".strip(),
           "SPEED_STEPS": m["steps"], "SPEED_CSTEP2_LEVELS": m["levels"], "SPEED_CSTEP2_MT": str(mt or m["mt"]),
           "SPEED_CSTEP2_DISTINCT": "1", "SPEED_VRAM_MIB": str(machine["vram_idle_mib"]),
           "SPEED_MIN_MEM_GIB": str(machine["min_mem_gib"]), "SPEED_QUIET_WAIT_S": "600",
           "SPEED_KV_PARENT": str(Path(machine["results"]) / "kv"), "SPEED_NOTE": f"gpu-lab {mode} {label} mt={mt or m['mt']}",
           "SPEED_CONTAINER_ENV": " ".join(env)}
    if mode == "accept":
        env.update(SPEED_ACCEPT_CORPUS=str(machine["accept_corpus"]), SPEED_ACCEPT_MAX_TOKENS="256",
                   SPEED_ACCEPT_REPEAT_FIRST="20", SPEED_ACCEPT_CONC="8")
    if config:
        env.update(SPEED_CONFIG=str(config), SPEED_FLAGS="", SPEED_EXTRA_FLAGS="", SPEED_PORT=str(PORT))
    if contract:
        env.update(contract)
    if overlay:   # kernel_overlay's [-v, HOST:TARGET:ro, ...]: run_pass.sh mounts each read-only and records its sha256
        env["SPEED_MOUNTS"] = " ".join(m.removesuffix(":ro") for m in overlay[1::2])
    out = day_dir(machine)
    if not dry:
        (Path(machine["results"]) / "kv").mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
    cmd = [str(RUN_PASS), str(model), label, str(out)] + ([str(home)] if home else [])
    rc = run(cmd, env, dry)
    print(f"gpu-lab: speed {label} rc={rc} -> {out / label}")
    return rc, out / label


def kl_ref(machine, ref):
    refs = machine.get("kl_refs", {})
    if ref not in refs:
        raise Refused(f"no KL reference '{ref}' in the machine config (known: {', '.join(sorted(refs)) or 'none'})")
    return refs[ref]


def kl_out(machine, label):
    return day_dir(machine) / f"kl-{label}.json"


def kl_run(machine, tag, model, home, ref, label, extra, dry, flags, config=None, env_pairs=()):
    """One kld_score.sh run: with the flags (1.x), or with the checked one-model configuration (2.x: config, which
    already holds the extra settings and the kld keys)."""
    rel = release(tag)
    ref_dir = kl_ref(machine, ref)
    out = kl_out(machine, label)
    env = {"KLD_IMAGE": rel["image"], "KLD_MODEL": str(model), "KLD_PLUGIN_HOME": str(home or ""),
           "KLD_FLAGS": " ".join(drop_flags(flags, NOT_IN_KL)), "KLD_VRAM_MIB": str(machine["vram_idle_mib"]),
           "KLD_CONTAINER_ENV": " ".join(env_pairs)}
    args = shlex.split(extra)
    if config:
        env.update(KLD_CONFIG=str(config), KLD_FLAGS="")
        args = []
    if not dry:
        out.parent.mkdir(parents=True, exist_ok=True)
    rc = run([str(KLD_SCORE), ref_dir, str(out)] + args, env, dry)
    print(f"gpu-lab: kl {label} rc={rc} -> {out}")
    return rc, out


def contract_file(name):
    """--contract: a contract in contract/contracts/ by name, or a file."""
    p = CONTRACTS / f"{name}.yaml" if re.match(r"^[a-z0-9_-]+$", name) else Path(name)
    if not p.is_file():
        known = ", ".join(sorted(q.stem for q in CONTRACTS.glob("*.yaml")))
        raise Refused(f"no contract {name!r} (a file, or one of: {known})")
    return p.resolve()


def one_word(value, what):
    """run_pass.sh splits SPEED_CONTRACT_ARGS on spaces, so every argument must be one word."""
    text = str(value)
    if not text or any(c.isspace() for c in text):
        raise Refused(f"{what} {text!r}: contract arguments reach the runner one word each")
    return text


def contract_spec():
    """contract/engine/spec.py of this checkout (PyYAML, as the contract runner needs): the runner's check names and
    its contract reader, so a wrong --only or contract is refused before any lock."""
    if str(HERE.parent) not in sys.path:
        sys.path.append(str(HERE.parent))
    from contract.engine import spec
    return spec


def chosen_checks(only):
    """--only as given (refusing a check the runner does not have), or every check."""
    known = contract_spec().CHECKS
    unknown = [c for c in only if c not in known]
    if unknown:
        raise Refused(f"--only {unknown[0]}: the contract runner has no such check (it has: {', '.join(known)})")
    return list(only) or list(known)


def contract_args(a, keys, machine_path, depth, only):
    """bin/gpu-lab-contract's arguments beyond url/model/contract/out: facts from the pass's own settings (so a `max`
    point means this server's max-num-seqs / max-model-len), its draft depth and --only, and, with --config, the SOL
    inputs."""
    args = ["--metrics-map", str(METRICS_MAP), "--spec-depth", str(depth)] + (["--only", *only] if only else [])
    for key in ("max-num-seqs", "max-model-len"):
        if key in keys:
            args += [f"--{key}", str(keys[key])]
    if a.project_link_gbps is not None and not a.config:
        raise Refused("--project-link-gbps needs --config: it re-prices the SOL floor's link term")
    if a.config:
        if not a.compute_dtype:
            raise Refused("--config needs --compute-dtype: which measured matrix ceiling the matmuls run at")
        tp = int(keys.get("tp", 1))
        args += ["--config", os.path.realpath(a.config), "--machine", str(machine_path), "--tp", str(tp),
                 "--compute-dtype", a.compute_dtype] + (["--bits", *a.bits] if a.bits else [])
        args += link_projection(a.project_link_gbps, machine_path, tp)
        args += single_card(a, machine_path, tp)
    return [one_word(w, "contract argument") for w in args]


def single_card(a, machine_path, tp):
    """A TP1 pass whose --env selects one card is priced at that card's own calibration (the machine file's
    kernel_card, the card single-card work runs on), not the slowest card's: without both, none."""
    selects = any(e.partition("=")[0] in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES") for e in a.env)
    card = json.loads(Path(machine_path).read_text()).get("kernel_card") if tp == 1 and selects else None
    return ["--card", card] if isinstance(card, str) and card.strip() else []


def link_projection(given, machine_path, tp):
    """A TP pass is judged at a stated card-to-card link (contract/engine/floors.py Projection): --project-link-gbps,
    else the machine file's project_link_gbps, else none (judged at the measured link_gbps). A TP1 pass has none."""
    if tp < 2:
        return []
    gbps = given if given is not None else json.loads(Path(machine_path).read_text()).get("project_link_gbps")
    if gbps is None:
        return []
    if isinstance(gbps, bool) or not isinstance(gbps, (int, float)) or gbps <= 0:
        raise Refused(f"project_link_gbps {gbps!r} in {machine_path}: a positive number of GB/s")
    return ["--project-link-gbps", str(gbps)]


def contract_env(contract, args):
    return {"SPEED_CONTRACT_BIN": str(CONTRACT_BIN), "SPEED_CONTRACT": str(contract), "SPEED_CONTRACT_MODEL": "m",
            "SPEED_CONTRACT_ARGS": " ".join(args)}


def contract_verdict(rc, pass_dir, dry):
    """The exit of a 1.x `gpu-lab contract`: the pass's own when it is not valid, else the contract runner's."""
    if dry or rc != 0:
        return rc
    rc_file, result = pass_dir / "contract" / "rc", pass_dir / "contract" / "result.json"
    if not rc_file.is_file():
        print(f"gpu-lab: the contract step left no exit code in {rc_file}", file=sys.stderr)
        return 1
    verdict = json.loads(result.read_text()).get("verdict") if result.is_file() else "missing (no result.json)"
    crc = int(rc_file.read_text().strip())
    print(f"gpu-lab: contract verdict {verdict} (exit {crc}) -> {result}")
    return crc


def gauge(text, name):
    """One sample of a /metrics gauge, its labels ignored; None when it is not there."""
    m = re.search(rf"^{re.escape(name)}(?:{{[^}}]*}})?\s+(\S+)", text, re.M)
    return float(m.group(1)) if m else None


def kv_layer(keys, pass_dir, dry, fixed=0.0, tokens=SMALL_KV_TOKENS):
    """The -kv pass's flag layer, from the main pass's keys and its /metrics at ready: the card reserve (whichever
    half of radiance's pair the main pass states) moved so the KV share keeps `fixed` bytes (fixed_kv_costs) plus
    `tokens` of KV at the main pass's bytes a token."""
    metrics = pass_dir / "metrics-ready.txt"
    if dry:
        print(f"# would size the -kv pass's card reserve from {metrics} ({KV_BYTES}, {KV_TOKENS})")
        return ""
    text = metrics.read_text() if metrics.is_file() else ""
    per_card, held = gauge(text, KV_BYTES), gauge(text, KV_TOKENS)
    if not per_card or not held:
        raise Refused(f"{metrics} has no {KV_BYTES} and {KV_TOKENS}: the -kv pass cannot be sized")
    keep = fixed + tokens * (per_card - fixed) / held + (KV_SLACK_MIB * 2**20 if fixed else 0)
    cut = max(0, math.floor((per_card - keep) / 2**20))
    if "gpu-memory-mib" in keys:
        return f"--gpu-memory-mib {int(keys['gpu-memory-mib']) - cut}"
    return f"--gpu-headroom-mib {int(keys.get('gpu-headroom-mib', RADIANCE_HEADROOM_MIB)) + cut}"


def fixed_kv_costs(server_log):
    """radiance's own account of its KV share's fixed costs (a hybrid model's recurrent state for every sequence
    slot), in bytes, from a server that refused a share too small for them; 0 when it printed none. KV_BYTES counts
    them and KV_TOKENS does not, so a -kv pass sized as if they were 0 is refused once, saying how much they are."""
    text = server_log.read_text(errors="replace") if server_log.is_file() else ""
    m = re.search(r"does not fit its fixed costs:\n(.*?)\n  vram_kv ", text, re.S)
    units = {"GiB": 2**30, "MiB": 2**20, "KiB": 2**10, "B": 1}
    return sum(float(n) * units[u] for n, u in re.findall(r"([0-9.]+) (GiB|MiB|KiB|B)\b", m.group(1))) if m else 0.0


def contract_passes(a):
    """The server variants a 2.x contract needs, in order, each (label, contract file, draft depth, --only, sized
    after the main pass): the main pass; <label>-kv, preemption alone with SMALL_KV_TOKENS of KV (kv_layer); 
    <label>-spec<N>, spec and decode at the draft depth (the main pass then runs at 0); <label>-soak, the soak tier,
    after a full contract. A -kv pass always follows a main pass, whose KV it is sized from."""
    path = contract_file(a.contract)
    try:
        contract = contract_spec().load(path)
    except ValueError as e:
        raise Refused(str(e)) from None
    chosen, passes, moved = chosen_checks(a.only), [], set()
    if contract.engine.preemption is not None and "preemption" in chosen:
        passes.append((f"{a.label}-kv", path, 0, ["preemption"], True))
        moved.add("preemption")
    spec_checks = [c for c in ("spec", "decode") if c in chosen]
    if a.spec_depth > 0 and spec_checks:
        passes.append((f"{a.label}-spec{a.spec_depth}", path, a.spec_depth, spec_checks, False))
        moved.add("spec")
    if contract.tier == "full" and "soak" in chosen:
        passes.append((f"{a.label}-soak", contract_file("soak"), 0, [], False))
        moved.add("soak")
    main = [c for c in chosen if c not in moved] or (["preemption"] if "preemption" in moved else [])
    only = main if len(main) < len(contract_spec().CHECKS) else []
    return ([(a.label, path, 0, only, False)] if main else []) + passes


def pass_problem(rc, pass_dir):
    """Why a contract pass has no verdict to merge (None when it has one): the pass is not valid (a runner that could
    not measure, exit 2, makes it so), or its contract step left no exit code."""
    if rc != 0:
        return f"is not valid (exit {rc}; {pass_dir / 'pass.log'})"
    if not (pass_dir / "contract" / "rc").is_file():
        return f"left no exit code in {pass_dir / 'contract' / 'rc'}"
    return None


def contract_command(machine, a, rel):
    """gpu-lab contract on a 2.x release: every pass of contract_passes in one GPU session; the exit is their merged
    verdict (<label>/contract/merged.json). Every configuration is written and --checked before any lock; the -kv
    pass's is written and checked again once the main pass has measured the KV it is sized from. A pass that is not
    valid ends the command, named."""
    base = profile_keys(machine, a.release, a.profile, a.flags, a.dry_run)
    overlay, record = kernel_overlay(a.overlay)
    with contextlib.ExitStack() as stack:
        tmp = None if a.dry_run else stack.enter_context(tempfile.TemporaryDirectory(prefix="gpu-lab-"))

        def plan(label, path, depth, only, layer):
            layers = [("mode contract", MODES["contract"]["extra"]),
                      ("--extra", f"--num-speculative-tokens {depth} {a.extra}"), (f"the {label} pass", layer)]
            config = yaml_config(a.release, base, layers, a.model, a.home, label, tmp, a.dry_run, overlay=overlay)
            keys = run_keys(base, layers, rel, a.release)
            return config, keys, contract_env(path, contract_args(a, keys, machine_file(a.machine), depth, only))

        passes = [(p, plan(*p[:4], "")) for p in contract_passes(a)]
        with gpu_session(machine, a.dry_run):
            results, main = [], None
            for (label, path, depth, only, sized), (config, keys, env) in passes:
                if sized:
                    config, keys, env = plan(label, path, depth, only, kv_layer(*main, a.dry_run))
                rc, d = speed_pass(machine, a.release, a.model, a.home, label, "contract", "", a.dry_run, [], a.env,
                                   config=config, contract=env, overlay=overlay)
                problem = None if a.dry_run else pass_problem(rc, d)
                fixed = fixed_kv_costs(d / "server.log") if sized and problem else 0.0
                if fixed:   # refused for its fixed costs, which it has now said: once more, sized for them
                    print(f"gpu-lab: {label} needs {fixed / 2**30:.2f} GiB of fixed KV costs a card; again as "
                          f"{label}2", file=sys.stderr)
                    label = f"{label}2"
                    config, keys, env = plan(label, path, depth, only, kv_layer(*main, a.dry_run, fixed))
                    rc, d = speed_pass(machine, a.release, a.model, a.home, label, "contract", "", a.dry_run, [],
                                       a.env, config=config, contract=env, overlay=overlay)
                    problem = pass_problem(rc, d)
                if problem:
                    print(f"gpu-lab: the contract pass {label} {problem}", file=sys.stderr)
                    return rc or 1
                main = main or (keys, d)
                results.append(str(d / "contract" / "result.json"))
            if record and not a.dry_run:   # after the passes: run_pass.sh refuses a pass directory that exists
                (day_dir(machine) / a.label / "overlay.json").write_text(json.dumps(record, indent=2) + "\n")
            return merge_passes(results, day_dir(machine) / a.label / "contract" / "merged.json", a.dry_run)


def merge_passes(results, out, dry):
    """The passes' merged verdict (bin/gpu-lab-contract verdict), written to out; its exit is the command's."""
    if not dry:
        out.parent.mkdir(parents=True, exist_ok=True)
    rc = run([str(CONTRACT_BIN), "verdict", *results, "--out", str(out)], {}, dry)
    print(f"gpu-lab: contract merged verdict of {len(results)} pass(es) (exit {rc}) -> {out}")
    return rc


def kernel_overlay(directory):
    """Mount individual files so an overlay cannot hide the rest of the release's installation."""
    if directory is None:
        return [], None
    root = Path(directory).resolve()
    install = root / "opt/radiance"
    if not install.is_dir():
        raise Refused(f"--overlay {directory}: no opt/radiance directory")
    files = sorted(p for p in install.rglob("*") if p.is_file())
    if not files:
        raise Refused(f"--overlay {directory}: no files under opt/radiance")
    mounts, records = [], []
    for path in files:
        target = "/" + path.relative_to(root).as_posix()
        mounts += ["-v", f"{path}:{target}:ro"]
        records.append({"file": target, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return mounts, {"path": str(root), "files": records}


def kernels_command(machine, a, dry):
    """radiance/kernel_contract.py over rad-kbench from the release image, on the one card --env selects; every
    refusal here comes before any lock is taken."""
    rel = release(a.release)
    mounts, overlay = kernel_overlay(a.overlay)
    if not any(e.partition("=")[0] in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES") for e in a.env):
        raise Refused("kernels runs on one card: select it with --env ROCR_VISIBLE_DEVICES=N (never the display card)")
    model = os.path.realpath(a.model)
    if not dry and not Path(model).is_file():
        raise Refused(f"no model file {model}")
    out = day_dir(machine) / f"kernels-{a.label}"
    if not dry and out.exists():
        raise Refused(f"refusing to overwrite {out}")
    # kernel_contract.py kills a run's docker client at its timeout, which leaves the container running: it is named,
    # and kernels_run removes it whatever happened (the image's busybox `timeout` does not stop a child as PID 1).
    name = f"gpu-lab-kbench-{a.label}-{os.getpid()}"
    prefix = ["docker", "run", "--rm", "--name", name, "--pull", "never", "--device", "/dev/kfd", "--device", "/dev/dri",
              "--security-opt", "seccomp=unconfined", "--security-opt", "label=disable",
              *[w for e in a.env for w in ("-e", e)], "-v", f"{os.path.dirname(model)}:/models:ro",
              "-v", f"{out}:{out}", *home_mounts(a.home), *mounts,
              "--entrypoint", "/opt/radiance/bin/rad-kbench", rel["image"],
              "-m", f"/models/{os.path.basename(model)}"]
    spec = [] if a.spec_depth is None else ["--spec-depth", str(a.spec_depth)]
    if a.max_seqs is not None:
        spec += ["--max-seqs", str(a.max_seqs)]
    if a.tp > 1:
        spec += ["--tp", str(a.tp)]
    if a.spec_depth is not None:
        prefix += ["--num-speculative-tokens", str(a.spec_depth)]
    if a.kv_cache_dtype is not None:   # the served cache width: attention and kv_store are checked at it
        prefix += ["--kv-cache-dtype", a.kv_cache_dtype]
    # kernel_card is the machine's explicit PCI selection for single-card kernel work.
    # A visibility index alone does not establish a PCI mapping.
    card = machine.get("kernel_card")
    calibration = (["--machine", str(machine_file(a.machine)), "--card", card]
                   if isinstance(card, str) and card.strip() else [])
    cmd = [str(HERE.parent / "bin/gpu-guard"), "run", "--job-name", f"kernels-{a.label}", "--",
           sys.executable, str(KERNEL_CONTRACT), "run", "--contract", str(contract_file(a.contract)),
           "--out", str(out), *calibration, *spec, "--"] + prefix
    return cmd, out, name, overlay


def kernels_run(cmd, out, name, label, dry, overlay=None):
    if not dry:
        out.mkdir(parents=True)
        if overlay is not None:
            (out / "overlay.json").write_text(json.dumps(overlay, indent=2) + "\n")
    try:
        rc = run(cmd, {}, dry)
    finally:
        if not dry:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
    print(f"gpu-lab: kernels {label} rc={rc} -> {out / 'result.json'}")
    return rc


def compare(paths):
    if all(p.endswith(".json") for p in paths):
        # kld_score.sh writes the reference it scored against into <report>.cmd ("# ref <dir>")
        refs = {line.split(" ", 2)[2].strip() for p in paths for line in Path(p + ".cmd").read_text().splitlines()
                if line.startswith("# ref ")}
        if len(refs) != 1:
            raise Refused(f"KL reports scored against different references: {sorted(refs)}")
        ref = refs.pop()
        for b in paths[1:]:
            subprocess.run([sys.executable, str(ROWS_COMPARE), ref, paths[0] + ".rows", b + ".rows"], check=False)
        return 0
    rows = {}
    for p in paths:
        r = subprocess.run([sys.executable, str(SUMMARIZE), "--all", p], capture_output=True, text=True, cwd="/tmp")
        for line in r.stdout.splitlines():
            cells = [c.strip() for c in line.split("|")]
            if len(cells) > 3 and cells[1] and cells[1][0].isalpha() and cells[1] not in ("metric",) \
                    and not cells[1].startswith("..."):
                rows.setdefault(cells[1], {})[p] = cells[2]
    names = [Path(p).name for p in paths]
    print("| metric | " + " | ".join(names) + " |\n|---|" + "---|" * len(paths))
    for metric, vals in rows.items():
        print(f"| {metric} | " + " | ".join(vals.get(p, "") for p in paths) + " |")
    return 0


def parse_arm(spec):
    name, _, rest = spec.partition("=")
    model, _, home = rest.partition("@")
    if not name or not model:
        raise Refused(f"--arm wants NAME=MODEL.rad[@HOME], got {spec!r}")
    return name, Path(model), (Path(home) if home else None)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gpu-lab", description=__doc__.split("\n\n")[0])
    ap.epilog = "For single-GPU experiments and trace analysis, use gpu-lab feedback --help."
    ap.add_argument("--machine", help="machine config (default $GPU_LAB_MACHINE or ~/.config/gpu-lab/machine.json)")
    ap.add_argument("--dry-run", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("speed", "kl", "contract"):
        s = sub.add_parser(name)
        s.add_argument("--release", required=True)
        s.add_argument("--model", required=True)
        s.add_argument("--home")
        s.add_argument("--label", required=True)
        s.add_argument("--extra", default="", help="flags appended after the production flags")
        given = s.add_mutually_exclusive_group(required=True)
        given.add_argument("--profile", help="the production flags of the release's deploy/compose/<profile>.yaml")
        given.add_argument("--flags", help="the server flags whole, instead of a profile (e.g. a one-card test model)")
        s.add_argument("--env", action="append", default=[], help="NAME=VALUE for the server container")
        if name == "speed":
            s.add_argument("--mode", choices=sorted(m for m in MODES if m != "contract"), default="full")
            s.add_argument("--mt", type=max_tokens, help="decode tokens a request in cstep2 (default: the mode's); "
                           "raise it when a small model ends its requests before the sampling window fills")
        elif name == "kl":
            s.add_argument("--ref", required=True)
        else:
            s.add_argument("--contract", required=True, help="fast, full, or a contract file (contract/README.md)")
            s.add_argument("--overlay", help="2.x: files under DIR/opt/radiance mounted read-only over the release "
                           "image in every pass (a patched build; each file's sha256 goes into the pass's provenance)")
            s.add_argument("--spec-depth", type=int, default=0, help="num-speculative-tokens for the run; 0 = off")
            s.add_argument("--config", help="the model's HF config.json, for SOL floors")
            s.add_argument("--compute-dtype", help="the measured matrix ceiling the matmuls run at, e.g. fp16")
            s.add_argument("--bits", nargs="+", action="extend", default=[], metavar="CLASS=N")
            s.add_argument("--project-link-gbps", type=float,
                           help="judge a TP server as if its card-to-card link ran at this many GB/s (default: the "
                                "machine file's project_link_gbps, else the measured link)")
            s.add_argument("--only", nargs="+", default=[], metavar="CHECK",
                           help="run only these contract checks (every pass narrowed to them)")
    s = sub.add_parser("kernels")
    s.add_argument("--release", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--home")
    s.add_argument("--label", required=True)
    s.add_argument("--contract", required=True, help="fast, full, or a contract file (contract/README.md)")
    s.add_argument("--spec-depth", type=int, help="draft depth rad-kbench declares at (default: the container's)")
    s.add_argument("--max-seqs", type=positive_int,
                   help="sequences declared (default: 8, stock rad-kbench 2.1.0's fixed value)")
    s.add_argument("--tp", type=positive_int, default=1,
                   help="declare rank 0's tensor-parallel shard shapes (default: 1)")
    s.add_argument("--overlay", help="files under DIR/opt/radiance mounted read-only over the release image")
    s.add_argument("--kv-cache-dtype", choices=("bf16", "i8"),
                   help="the KV cache width rad-kbench declares at; give the served one (default: rad-kbench's, bf16)")
    s.add_argument("--env", action="append", default=[], help="NAME=VALUE for the container; must select one card")
    s = sub.add_parser("ab")
    s.add_argument("--release", required=True)
    s.add_argument("--mode", choices=sorted(MODES), default="full")
    s.add_argument("--mt", type=max_tokens, help="decode tokens a request in cstep2 (default: the mode's)")
    s.add_argument("--arm", action="append", required=True, help="NAME=MODEL.rad[@HOME]; one pass each, in order")
    s.add_argument("--extra", action="append", default=[], help='NAME="flags" for one arm')
    s.add_argument("--profile", required=True, help="the release's deploy/compose/<profile>.yaml")
    s = sub.add_parser("compare")
    s.add_argument("runs", nargs="+")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "compare":
            return compare(a.runs)
        machine = load_machine(a.machine)
        rel = release(a.release)
        if a.cmd == "kernels":
            cmd, out, name, overlay = kernels_command(machine, a, a.dry_run)
            with gpu_session(machine, a.dry_run):
                return kernels_run(cmd, out, name, a.label, a.dry_run, overlay)
        if a.cmd == "contract" and rel.get("yaml_config_only"):
            return contract_command(machine, a, rel)
        if a.cmd == "contract" and a.overlay:
            raise Refused("--overlay needs a 2.x release (one configuration file a pass)")
        if a.cmd == "contract":   # 1.x: one pass, as given
            a.mode = "contract"
            a.extra = f"--num-speculative-tokens {a.spec_depth} {a.extra}".strip()
        if a.cmd == "ab":
            extras = dict(e.split("=", 1) for e in a.extra)
            stamp = datetime.datetime.now().strftime("%H%M")
            runs = [(model, home, f"{a.mode}-{name}-{stamp}", extras.get(name, ""))
                    for name, model, home in map(parse_arm, a.arm)]
        else:
            runs = [(a.model, a.home, a.label, a.extra)]
        with contextlib.ExitStack() as stack:
            # Everything a run's server is told is resolved, and for 2.x written and checked, before any lock.
            if rel.get("yaml_config_only"):
                tmp = None if a.dry_run else stack.enter_context(tempfile.TemporaryDirectory(prefix="gpu-lab-"))
                base = profile_keys(machine, a.release, a.profile, getattr(a, "flags", None), a.dry_run)
                flags, configs = [], []
                for model, home, label, extra in runs:
                    if a.cmd == "kl":
                        kl = (kl_ref(machine, a.ref), kl_out(machine, label))
                        configs.append(yaml_config(a.release, base, [("--extra", extra)], model, home, f"kl-{label}",
                                                   tmp, a.dry_run, kl))
                    else:
                        layers = [(f"mode {a.mode}", MODES[a.mode]["extra"]), ("--extra", extra)]
                        configs.append(yaml_config(a.release, base, layers, model, home, label, tmp, a.dry_run))
                keys = {}   # a 2.x contract runs as contract_command
            else:
                flags = production_flags(machine, a.release, a.profile, getattr(a, "flags", None), a.dry_run)
                configs = [None] * len(runs)
                keys = flag_keys(flags + shlex.split(a.extra), rel, a.release, "the flags") if a.cmd == "contract" else {}
            contract = None
            if a.cmd == "contract":
                only = chosen_checks(a.only) if a.only else []
                args = contract_args(a, keys, machine_file(a.machine), a.spec_depth, only)
                contract = contract_env(contract_file(a.contract), args)
            with gpu_session(machine, a.dry_run):
                if a.cmd in ("speed", "contract"):
                    rc, d = speed_pass(machine, a.release, a.model, a.home, a.label, a.mode, a.extra, a.dry_run,
                                       flags, a.env, getattr(a, "mt", None), config=configs[0], contract=contract)
                    return contract_verdict(rc, d, a.dry_run) if a.cmd == "contract" else rc
                if a.cmd == "kl":
                    return kl_run(machine, a.release, a.model, a.home, a.ref, a.label, a.extra, a.dry_run, flags,
                                  config=configs[0], env_pairs=a.env)[0]
                results, bad = [], 0
                for (model, home, label, extra), config in zip(runs, configs):
                    rc, d = speed_pass(machine, a.release, model, home, label, a.mode, extra, a.dry_run, flags,
                                       mt=a.mt, config=config)
                    results.append(str(d))
                    bad |= rc != 0
                if not a.dry_run:
                    compare(results)
                return 1 if bad else 0
    except Refused as e:
        print(f"gpu-lab: refused: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
