"""workqueue.py -- run gpu-lab jobs that sandboxed workers (no Docker, no GPU) request from their own worktrees.

    gpu-lab-queue serve --kind build|gpu WORKTREE [WORKTREE...]
    touch ~/.config/gpu-lab/reload-gpu      # the gpu loop re-execs itself (new code, config) between two jobs

A worker writes <worktree>/.gpu-lab/req-<id>.json (write a .tmp, then rename). This loop runs it -- one job at a time
per kind, so two loops (build, gpu) serve CPU builds and GPU jobs side by side -- and writes <worktree>/.gpu-lab/
res-<id>.json {"id", "job", "rc", "log", "outputs", "tail"} with the whole log beside it. Jobs (an allowlist; anything
else is refused by name, and every value is checked before anything runs):

  build    {"release": ""}: the worktree in the toolchain image into build-hip/ against that release's radiance
           prefix (default: the queue's release), keep-going, then build-hip/home and host ctest; it records the
           release and plugin ABI it built against in build-hip/gpu-lab-build.json                             [build]
  suites   {"groups": [...]}: the kernel suites (queue config "suites_script") in a session on the kernel card  [gpu]
  kbench   {"binary": "build-hip/...", "args": [...]}: one bench binary the queue config's "kbench" entry names,
           run inside the kernel card's session container with that entry's env                               [gpu]
  kbench-trace  the same in the trace image under `rocprofv3 --kernel-trace --stats` (csv in logs-<id>/trace/)  [gpu]
  speed    {"model", "setup", "mode", "label", "home": "self"|"none", "env": {}, "extra": "", "release": ""}: one
           gpu-lab pass                                                                                         [gpu]
  kl       {"model", "setup", "label", "home": "self"|"none", "extra": "", "release": ""}: gpu-lab kl against
           "kl_ref"                                                                                             [gpu]
A request is a JSON object; a value of the wrong type is refused by name, never a crash of the loop. The setup's
extra flags come before the request's (a later flag wins), and the request's env over the setup's. A "home": "self"
request is refused unless the worktree's plugin was built against the plugin ABI of the release it asks for
(releases.json "abi"; the build's record, or -- a build from before it, with one radiance_prefix -- the prefix's
RAD_ABI_VERSION): radiance refuses a plugin of another ABI at start, after the GPU slot was taken.

Sessions (suites, kbench) run under radiance/session.sh, gpu-lab's own runner (its header says why and what it costs).
What runs a worker's code: the build (inside the toolchain container, no network) and the GPU jobs (inside the session
or engine container, with only the worktree / plugin home mounted). The suites script is the operator's; what it runs
on the host is the operator's choice.

~/.config/gpu-lab/queue.json ($GPU_LAB_QUEUE) names everything a job uses:
  release, results            the default radiance release (a request may name another in releases.json); where
                              gpu-lab puts runs (the machine config's "results")
  build_image, radiance_prefix  the toolchain image and the radiance install the build compiles against: one path, or
                              {"<release>": "<path>"} for builds against more than one release (the prefix's
                              abi/rad_abi.h or include/radiance/rad_abi.h must define that release's ABI)
  kernel_card, kernel_lock    the card (PCI address) and lock file of suites and kbench sessions
  devcheck                    the session's device-check binary, relative to the worktree (session.sh says its output)
  trace_image                 the session image for kbench-trace (the build image plus what rocprofv3 loads)
  suites_script               the host command of a suites session
  kbench                      {"<binary relative to the worktree>": {"env": {"NAME": "value"}}}: the bench binaries a
                              kbench request may run, and the environment each runs with
  kl_ref                      the machine config's KL reference a kl request scores against
  models                      {"<name>": "<host path of a .rad>"}
  setups                      {"<name>": {"flags": "..." | "profile": "<release compose profile>", "extra": "...",
                              "env": {}}}: a setup with no flags takes the release profile's production flags
  priority                    worktrees whose requests run first
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

from gpu_lab.paths import ROOT

HERE = ROOT / "radiance"
GPULAB = HERE.parent / "bin/gpu-lab"
NAME = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
ENVKEY = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
KIND = {"build": "build", "suites": "gpu", "kbench": "gpu", "kbench-trace": "gpu", "speed": "gpu", "kl": "gpu"}


class Refused(Exception):
    pass


def load_config():
    p = Path(os.environ.get("GPU_LAB_QUEUE") or Path.home() / ".config/gpu-lab/queue.json")
    return json.loads(p.read_text())


def token(v, what):
    if not isinstance(v, str) or not NAME.match(v):
        raise Refused(f"{what} must match {NAME.pattern}, got {v!r}")
    return v


def plain_words(v, what):
    """A string of flags or a list of argv words, none with shell or path-escape characters."""
    words = v.split() if isinstance(v, str) else v
    if not isinstance(words, list) or len(words) > 64:
        raise Refused(f"{what} must be a string or a list of at most 64 words")
    for w in words:
        if not isinstance(w, str) or not re.match(r"^[A-Za-z0-9._=:,/+-]{1,200}$", w) or ".." in w:
            raise Refused(f"{what}: word {w!r} has a character outside [A-Za-z0-9._=:,/+-] or a '..'")
    return words


def worktree_path(v, what):
    """One plain word (see plain_words) naming a path relative to the worktree."""
    if not isinstance(v, str) or v.startswith("/") or len(plain_words(v, what)) != 1:
        raise Refused(f"{what} must be one path relative to the worktree, got {v!r}")
    return v


def env_pairs(env, what):
    """["NAME=value", ...] from a dict of plain names and values."""
    if not isinstance(env, dict):
        raise Refused(f"{what} must be an object of NAME: value")
    for k, v in env.items():
        if not ENVKEY.match(k) or not isinstance(v, str) or not re.match(r"^[A-Za-z0-9._,:=/+-]{0,200}$", v):
            raise Refused(f"{what} {k}={v!r} is not NAME=plain-value")
    return [f"{k}={v}" for k, v in env.items()]


def releases():
    return json.loads((HERE / "releases.json").read_text())


def known_release(req, cfg):
    """The release a request names (a known one), else the queue's."""
    release = token(req.get("release", cfg.get("release")), "release")
    if release not in releases():
        raise Refused(f"release {release!r} is not in releases.json")
    return release


def prefix_for(cfg, release):
    """The radiance prefix builds for `release` compile against: the queue config's one path, or its entry."""
    p = cfg.get("radiance_prefix")
    if isinstance(p, dict):
        if release not in p:
            raise Refused(f"the queue config's radiance_prefix has no prefix for radiance {release} "
                          f"(it has: {', '.join(sorted(p)) or 'none'})")
        p = p[release]
    if not isinstance(p, str) or not p:
        raise Refused("the queue config's radiance_prefix must be a path or {\"<release>\": \"<path>\"}")
    return p


def prefix_abi(prefix):
    """RAD_ABI_VERSION of a radiance prefix: its abi/rad_abi.h (a source tree) or include/radiance/rad_abi.h (an
    install)."""
    for rel in ("abi/rad_abi.h", "include/radiance/rad_abi.h"):
        f = Path(prefix, rel)
        if f.is_file():
            m = re.search(r"^#define RAD_ABI_VERSION (\d+)u?\b", f.read_text(errors="replace"), re.M)
            if not m:
                raise Refused(f"{f} defines no RAD_ABI_VERSION")
            return int(m.group(1))
    raise Refused(f"no rad_abi.h in the radiance prefix {prefix} (looked for abi/ and include/radiance/)")


BUILD_RECORD = "build-hip/gpu-lab-build.json"   # {"release", "abi"}: what the worktree's last build compiled against


def built_abi(wt, cfg):
    """(what, ABI) the worktree's plugin home was built against: the build's record, or -- a build from before it --
    the queue config's one radiance prefix."""
    f = Path(wt, BUILD_RECORD)
    if f.is_file():
        try:
            rec = json.loads(f.read_text())
        except ValueError:
            rec = None
        if not isinstance(rec, dict) or not isinstance(rec.get("abi"), int) or isinstance(rec.get("abi"), bool):
            raise Refused(f"{BUILD_RECORD} is not a build record: request a build")
        return f"radiance {rec.get('release')}", rec["abi"]
    p = cfg.get("radiance_prefix")
    if isinstance(p, str) and p:
        return f"the radiance prefix {p}", prefix_abi(p)
    raise Refused(f"no {BUILD_RECORD} (the ABI the plugin home was built against): request a build")


def session(cfg, logdir, image):
    """radiance/session.sh on the kernel card, and the environment it reads (its header says what each is)."""
    argv = ["timeout", "7200", str(HERE / "session.sh"), cfg["kernel_card"], cfg["kernel_lock"], str(logdir), "--"]
    return argv, {"GPU_LAB_CARD_SCOPED": "1", "GPU_LAB_IMAGE": image,
                  "GPU_LAB_DEVCHECK": worktree_path(cfg.get("devcheck"), "queue config devcheck")}


# The keys each job reads; any other key in a request is refused rather than ignored.
TAKES = {
    "build": {"job", "release"},
    "suites": {"job", "groups"},
    "kbench": {"job", "binary", "args"},
    "kbench-trace": {"job", "binary", "args"},
    "speed": {"job", "model", "setup", "mode", "label", "home", "env", "extra", "release", "flags", "mt"},
    "kl": {"job", "model", "setup", "label", "home", "extra", "release", "flags"},
}


def command(job, req, wt, cfg, logdir):
    """The argv (and extra env) for one request; raises Refused before anything runs."""
    if not isinstance(job, str) or job not in KIND:
        raise Refused(f"unknown job {job!r} (known: {', '.join(sorted(KIND))})")
    if not isinstance(req, dict):
        raise Refused("a request must be a JSON object")
    unknown = sorted(set(req) - TAKES[job])
    if unknown:   # a key the job does not read would be silently ignored (a kbench "env" was): refuse it
        raise Refused(f"{job} does not take {', '.join(unknown)} (it takes: {', '.join(sorted(TAKES[job] - {'job'}))})")
    if job == "build":
        release = known_release(req, cfg)
        prefix = prefix_for(cfg, release)
        abi, want = prefix_abi(prefix), releases()[release]["abi"]
        if abi != want:
            raise Refused(f"the radiance prefix {prefix} defines plugin ABI {abi}, radiance {release} has ABI {want} "
                          "(releases.json): fix the queue config's radiance_prefix")
        record = json.dumps({"release": release, "abi": abi})
        script = ("cmake -S . -B build-hip -DCMAKE_PREFIX_PATH=/stage-prefix -DCMAKE_BUILD_TYPE=Release && "
                  "nice -n 19 cmake --build build-hip -j 8 -- -k; b=$?; "
                  "cmake --install build-hip --prefix /work/build-hip/home > /dev/null; "
                  f"printf '%s\\n' {shlex.quote(record)} > /work/{BUILD_RECORD}; "
                  "ctest --test-dir build-hip -L host --output-on-failure; t=$?; "
                  "echo \"build exit $b, host tests exit $t\"; [ $b -eq 0 ] && [ $t -eq 0 ]")
        return ["timeout", "3600", "docker", "run", "--rm", "--network", "none", "--security-opt", "label=disable",
                "-v", f"{wt}:/work", "-v", f"{prefix}:/stage-prefix:ro", "-w", "/work",
                cfg["build_image"], "sh", "-c", script], {}
    if job == "suites":
        groups = req.get("groups", ["all"])
        if not isinstance(groups, list):
            raise Refused("groups must be a list of names")
        groups = [token(g, "group") for g in groups]
        argv, senv = session(cfg, logdir, cfg["build_image"])
        return argv + [cfg["suites_script"], str(logdir)] + groups, {**senv, "SUITES_BUILD": "build-hip"}
    if job in ("kbench", "kbench-trace"):
        benches = cfg.get("kbench", {})
        binary = req.get("binary")
        if not isinstance(binary, str) or binary not in benches:
            raise Refused(f"kbench binary {binary!r} is not in the queue config's kbench entry "
                          f"(known: {', '.join(sorted(benches)) or 'none'})")
        worktree_path(binary, "kbench binary")
        if not Path(wt, binary).is_file():
            raise Refused(f"no {binary} in the worktree: request a build first")
        args = plain_words(req.get("args", []), "args")
        env = env_pairs(benches[binary].get("env", {}), f"kbench {binary} env")
        exe = [str(HERE / "in_container.sh")] + (["env"] + env if env else [])
        image = cfg["build_image"]
        if job == "kbench-trace":   # a bench launches outside the engine, so rocprofv3 can trace it (the engine it cannot)
            out = "/work/" + str(Path(logdir).relative_to(wt)) + "/trace"
            exe += ["rocprofv3", "--kernel-trace", "--stats", "--output-format", "csv", "-d", out, "-o", "trace", "--"]
            image = cfg["trace_image"]
        argv, senv = session(cfg, logdir, image)
        return argv + exe + [binary] + args, senv
    for key in ("model", "setup", "home"):
        if key in req and not isinstance(req[key], str):
            raise Refused(f"{key} must be a name, not {req[key]!r}")
    model = cfg["models"].get(req.get("model"))
    setup = cfg["setups"].get(req.get("setup"))
    if not model or not setup:
        raise Refused(f"model must be one of {sorted(cfg['models'])} and setup one of {sorted(cfg['setups'])}")
    if not isinstance(setup, dict):
        raise Refused(f"the queue config's setup {req['setup']!r} is not an object")
    home = {"self": str(Path(wt) / "build-hip/home"), "none": None}.get(req.get("home", "self"), "bad")
    if home == "bad":
        raise Refused("home must be 'self' (the worktree's build-hip/home) or 'none'")
    if home and not Path(home, "kernels").is_dir():
        raise Refused(f"no plugin home at {home}: request a build first")
    label = token(req.get("label"), "label")
    # the setup's extra flags, then the request's: gpu-lab and radiance take a repeated flag's last value
    setup_extra = setup.get("extra") or ""
    if not isinstance(setup_extra, str):
        raise Refused(f"the queue config's setup {req['setup']!r} extra must be a string of flags")
    extra = " ".join(setup_extra.split() + plain_words(req.get("extra", ""), "extra"))
    release = known_release(req, cfg)   # a request may name another known release (version A/B)
    if home:
        what, abi = built_abi(wt, cfg)
        want = releases()[release]["abi"]
        if abi != want:
            raise Refused(f"the plugin home was built against {what} (plugin ABI {abi}); radiance {release} has ABI "
                          f"{want} and refuses it at start: request a build with \"release\": \"{release}\"")
    argv = [str(GPULAB), job, "--release", release, "--model", model, "--label", label, "--extra", extra]
    # A request's own "flags" replace the setup's (a flag-tuning campaign sweeps them per arm); else the setup's,
    # else the production flags of the release profile the setup names. Same word check as "extra".
    flags = " ".join(plain_words(req["flags"], "flags")) if "flags" in req else setup.get("flags")
    if flags:
        argv += ["--flags", flags]
    elif setup.get("profile"):   # a 1.x compose profile, or a 2.x fleet entry FLEET:ENTRY
        profile = setup["profile"]
        if not isinstance(profile, str) or not all(token(part, "setup profile") for part in profile.split(":", 1)):
            raise Refused(f"setup profile must be a name or FLEET:ENTRY, not {profile!r}")
        argv += ["--profile", profile]
    else:
        raise Refused(f"setup {req.get('setup')!r} has neither flags nor a profile (the release's deploy/compose/"
                      "<profile>.yaml)")
    if home:
        argv += ["--home", home]
    if job == "speed":
        mode = req.get("mode", "ident")
        if mode not in ("ident", "full", "mtp", "accept"):
            raise Refused("mode must be ident, full, mtp or accept")
        argv += ["--mode", mode]
        if "mt" in req:   # cstep2's decode tokens a request; gpu-lab range-checks it
            if not isinstance(req["mt"], int) or isinstance(req["mt"], bool):
                raise Refused(f"mt must be a whole number, not {req['mt']!r}")
            argv += ["--mt", str(req["mt"])]
        env_pairs(setup.get("env", {}), f"setup {req['setup']} env")
        env_pairs(req.get("env", {}), "env")
        for pair in env_pairs({**setup.get("env", {}), **req.get("env", {})}, "env"):
            argv += ["--env", pair]
        return argv, {}
    if "kl_ref" not in cfg:
        raise Refused("the queue config names no kl_ref (the machine config's KL reference a kl request scores against)")
    return argv + ["--ref", cfg["kl_ref"]], {}


def outputs(job, req, cfg, logdir):
    if job in ("speed", "kl"):
        day = time.strftime("%Y%m%d")
        name = req.get("label") if job == "speed" else f"kl-{req.get('label')}.json"
        return [str(Path(cfg["results"]) / day / name)]
    if job == "suites":
        return [str(logdir)]
    return []


def serve_one(wt, req_path, cfg):
    req_id = req_path.stem[len("req-"):]
    res = req_path.with_name(f"res-{req_id}.json")
    log = req_path.with_name(f"log-{req_id}.txt")
    logdir = req_path.parent / f"logs-{req_id}"
    job, rc, outs = "?", 2, []
    with open(log, "w") as lf:
        try:
            req = json.loads(req_path.read_text())
            if not isinstance(req, dict):
                raise Refused("a request must be a JSON object")
            job = req.get("job", "?")
            argv, env = command(job, req, wt, cfg, logdir)
            logdir.mkdir(exist_ok=True)
            outs = outputs(job, req, cfg, logdir)
            lf.write("# " + " ".join(argv) + "\n")
            lf.flush()
            rc = subprocess.run(argv, cwd=wt, env={**os.environ, **env}, stdout=lf, stderr=subprocess.STDOUT).returncode
        except (Refused, ValueError, KeyError) as e:
            lf.write(f"refused: {e}\n")
        except Exception as e:   # a bad request or config must never end the loop: recorded, and the next one runs
            lf.write(f"refused: {type(e).__name__}: {e}\n")
    job = job if isinstance(job, str) else repr(job)
    tail = log.read_text()[-6000:]
    tmp = res.with_suffix(".tmp")
    tmp.write_text(json.dumps({"id": req_id, "job": job, "rc": rc, "log": str(log), "outputs": outs, "tail": tail}))
    tmp.rename(res)
    req_path.unlink(missing_ok=True)
    print(f"{time.strftime('%FT%TZ', time.gmtime())} {wt} {job} {req_id} rc={rc}", file=sys.stderr, flush=True)


def next_request(wt, kind):
    """The worktree's oldest request of this kind, or None."""
    q = Path(wt) / ".gpu-lab"
    reqs = []
    for req_path in q.glob("req-*.json") if q.is_dir() else []:
        try:
            req = json.loads(req_path.read_text())
            job = req.get("job") if isinstance(req, dict) else None
            mtime = req_path.stat().st_mtime
        except FileNotFoundError:   # the other loop took it between the glob and the read
            continue
        except ValueError:
            job, mtime = None, 0
        if KIND.get(job if isinstance(job, str) else None, "gpu") == kind:   # a malformed one: the gpu loop refuses it
            reqs.append((mtime, req_path))
    return min(reqs)[1] if reqs else None


RELOAD = Path.home() / ".config/gpu-lab"   # touch reload-<kind> here: the loop re-execs itself between jobs


def serve(kind, worktrees, cfg):
    """Round robin: one request per worktree per turn, oldest first, so one busy worker cannot starve the others."""
    while True:
        flag = RELOAD / f"reload-{kind}"
        if flag.exists():   # pick up new code or config without killing a running job
            flag.unlink()
            print(f"{time.strftime('%FT%TZ', time.gmtime())} reloading", file=sys.stderr, flush=True)
            os.execv(sys.executable, [sys.executable] + sys.argv)
        cfg = load_config()
        # queue.json "priority": worktrees whose requests run before anyone else's (the coordinator's lever when one
        # lane gates the others); everyone else waits, round robin resumes when they have nothing queued.
        urgent = [wt for wt in cfg.get("priority", []) if wt in worktrees and next_request(wt, kind)]
        if urgent:
            serve_one(urgent[0], next_request(urgent[0], kind), cfg)
            continue
        served = False
        for wt in worktrees:
            req_path = next_request(wt, kind)
            if req_path:
                serve_one(wt, req_path, cfg)
                served = True
        if not served:
            time.sleep(3)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gpu-lab queue")
    ap.add_argument("action", choices=["serve"])
    ap.add_argument("--kind", choices=["build", "gpu"], required=True)
    ap.add_argument("worktrees", nargs="+")
    a = ap.parse_args(argv)
    serve(a.kind, [str(Path(w).resolve()) for w in a.worktrees], load_config())


if __name__ == "__main__":
    main()
