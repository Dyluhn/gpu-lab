"""Test an inference engine over HTTP, a local command or a persistent JSON Lines adapter."""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import uuid
from pathlib import Path

from gpu_lab.engines import guarded
from gpu_lab.engines.profile import PRESETS
from gpu_lab.engines.runner import DEFAULTS, describe, prepare, run
from gpu_lab.feedback.session import save
from gpu_lab.hardware import BACKENDS


def parser():
    p = argparse.ArgumentParser(prog="gpu-lab engine", description=__doc__, allow_abbrev=False)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--profile", type=Path, help="engine TOML file, including custom HTTP and local adapters"
    )
    source.add_argument("--url", help="HTTP server root for a preset")
    p.add_argument("--protocol", choices=PRESETS, help="with --url (default openai chat)")
    p.add_argument("--model", help="served model name for --url")
    p.add_argument("--stream", action="store_true", help="measure time to first content chunk with --url")
    p.add_argument("--api-key-env", help="environment variable holding the bearer token for --url")
    cases = p.add_mutually_exclusive_group(required=True)
    cases.add_argument("--cases", type=Path, help="JSON Lines inputs and optional expected answers")
    cases.add_argument("--prompt", help="one public text input (use --cases for private data)")
    p.add_argument("--max-tokens", type=int, default=DEFAULTS["max_tokens"])
    p.add_argument("--repeat", type=int, default=DEFAULTS["repeat"], help="passes over all cases")
    p.add_argument(
        "--warmup", type=int, default=DEFAULTS["warmup"], help="unmeasured requests before the run"
    )
    p.add_argument(
        "--concurrency", type=int, default=DEFAULTS["concurrency"], help="maximum in-flight requests"
    )
    p.add_argument(
        "--timeout", type=float, default=DEFAULTS["timeout"], help="per-request timeout in seconds"
    )
    local = p.add_argument_group("Optional GPU guard for local adapters")
    local.add_argument("--device", help="one PCI address or backend ordinal")
    local.add_argument("--backend", choices=BACKENDS)
    local.add_argument("--expect-pci", help="also require this exact PCI address")
    local.add_argument("--idle-mib", type=int, help="maximum residual memory before startup (default 512)")
    local.add_argument("--lock", action="append", type=Path, help="additional advisory lock file")
    p.add_argument("--out", type=Path, help="write result.json in a new directory")
    p.add_argument(
        "--dry-run", action="store_true", help="validate without contacting or launching the engine"
    )
    p.add_argument("--json", action="store_true", help="print one JSON object including per-request timings")
    return p


def interrupt(_signum, _frame):
    raise KeyboardInterrupt


def main(argv=None):
    args = parser().parse_args(argv)
    previous = signal.signal(signal.SIGTERM, interrupt)
    created = False
    try:
        direct = None
        if args.profile is None:
            direct = {
                "schema": 1,
                "protocol": args.protocol or "openai",
                "url": args.url,
                "model": args.model,
                "stream": args.stream,
            }
            if args.api_key_env is not None:
                direct["api_key_env"] = args.api_key_env
        elif any(v is not None for v in (args.protocol, args.model, args.api_key_env)) or args.stream:
            raise ValueError(
                "set protocol, model, stream and api_key_env in the profile when using --profile"
            )
        job = prepare(
            args.profile,
            args.cases,
            direct=direct,
            prompt=args.prompt,
            **{k: vars(args)[k] for k in DEFAULTS},
        )
        selection = {k: vars(args)[k] for k in ("device", "backend", "expect_pci", "idle_mib", "lock")}
        guarded.validate(job, **selection)
        if args.out and (args.out.exists() or args.out.is_symlink()):
            raise ValueError("use a new output directory")
        if args.dry_run:
            data = {**job.plan(), "verdict": "planned", "exit_code": 0}
            if args.device:
                data["device"] = {
                    "requested": args.device,
                    "backend": args.backend,
                    "expected_pci": args.expect_pci,
                }
        else:
            if args.device and not args.out:
                args.out = Path("runs/engine") / uuid.uuid4().hex[:12]
            if args.out:
                args.out.mkdir(mode=0o700, parents=True)
                created = True
            data = guarded.run_guarded(job, args) if args.device else run(job)
    except (
        TypeError,
        ValueError,
        OSError,
        OverflowError,
        RecursionError,
        KeyError,
        subprocess.TimeoutExpired,
    ) as exc:
        data = {"schema": 1, "verdict": "error", "exit_code": 2, "reason": str(exc)}
    finally:
        signal.signal(signal.SIGTERM, previous)
    if created:
        save(args.out / "result.json", data)
    if args.json:
        print(json.dumps(data, allow_nan=False))
    elif data["exit_code"] in (2, 130):
        print("gpu-lab engine: " + data["reason"], file=sys.stderr)
    elif args.dry_run:
        print(
            f"DRY RUN   {job.profile.protocol}   {len(job.cases) * args.repeat} requests, {args.warmup} warm-up"
        )
    else:
        print(f"{data['verdict'].upper()}   {describe(data)}")
        if args.device:
            print(f"Result  {data['result']}")
    return data["exit_code"]
