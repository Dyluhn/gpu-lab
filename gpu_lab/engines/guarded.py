"""Route a trusted local adapter through the same reservation and guard as GPU workers."""

from __future__ import annotations

import json
import signal
import sys
from pathlib import Path

if not __package__:
    # The guard starts this file in isolated mode, independent of cwd and PYTHONPATH.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gpu_lab.engines.profile import LOCAL, Profile
from gpu_lab.engines.runner import Job, run
from gpu_lab.feedback.devices import discover, select
from gpu_lab.feedback.session import Session, load_object, reserve


def validate(job, *, device=None, backend=None, expect_pci=None, idle_mib=None, lock=None):
    if device is None:
        if any(x is not None for x in (backend, expect_pci, idle_mib, lock)):
            raise ValueError("local GPU options require --device")
        return
    if job.profile.protocol not in LOCAL:
        raise ValueError(
            "only a local command or stdio adapter can select a GPU. The HTTP server owns its devices"
        )
    if "," in device or not device:
        raise ValueError("select a single GPU for the local engine")
    if idle_mib is not None and idle_mib < 0:
        raise ValueError("expected a nonnegative idle limit")


def run_guarded(job, args):
    inventory = discover(backend=args.backend) if args.backend else discover()
    gpu = select(inventory, args.device, args.expect_pci)
    session = Session(gpu, args.out, 512 if args.idle_mib is None else args.idle_mib, 30)
    with reserve(gpu, args.lock or ()):
        identity = session.probe()
        total = len(job.cases) * args.repeat + args.warmup
        session.timeout = 30 + (args.timeout + 2) * total
        # Keep prompts, answers and the local argv out of logs and process listings.
        # The pipe also freezes the exact validated project data.
        payload = json.dumps(
            {
                "profile": job.profile.settings,
                "root": str(job.profile.root),
                "profile_digest": job.profile.digest,
                "case_digest": job.digest,
                "cases": job.cases,
                "options": job.options,
            },
            allow_nan=False,
            ensure_ascii=False,
        ).encode()
        directory = session.run("engine", [sys.executable, "-IB", Path(__file__).resolve()], stdin=payload)
    result = load_object(directory / "stdout.log")
    if any(result.get(k) != v for k, v in job.plan().items()):
        raise ValueError("engine results do not match the selected inputs")
    result["device"] = {"backend": gpu.backend, "pci": gpu.pci, "arch": identity["arch"]}
    result["result"] = str(args.out / "result.json")
    return result


def interrupt(_sig, _frame):
    raise KeyboardInterrupt


def worker():
    payload = json.load(sys.stdin)
    profile = payload["profile"]
    job = Job(
        Profile(profile["protocol"], profile, Path(payload["root"]), payload["profile_digest"]),
        payload["cases"],
        payload["case_digest"],
        payload["options"],
    )
    signal.signal(signal.SIGTERM, interrupt)
    result = run(job)
    # The supervisor propagates the engine verdict separately from guard/worker failures.
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    worker()
