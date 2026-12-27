"""Measure a trusted, independently checked workload on explicitly selected GPUs."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from gpu_lab.feedback.devices import discover, select_group
from gpu_lab.feedback.judge import judge, order
from gpu_lab.feedback.session import (
    ROOT,
    Session,
    calibrate,
    file_record,
    load_object,
    reserve,
    save,
    verify_machine,
)
from gpu_lab.feedback.worker import Worker
from gpu_lab.hardware import BACKENDS
from gpu_lab.paths import PACKAGE


def sizes(raw):
    values = [int(v) for v in raw.split(",")]
    if not values or min(values) < 1 or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("expected a list of distinct positive sizes")
    return values


EXIT = {"failed": 1, "regressed": 1, "error": 2, "interrupted": 130, "incomplete": 3, "inconclusive": 3}


class FeedbackParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(f"{self.prog}: {message}. Run {self.prog} --help")


def parser(*, standalone_calibration=False):
    p = FeedbackParser(prog="gpu-lab feedback", description=__doc__, allow_abbrev=False)
    subs = p.add_subparsers(dest="action", required=True)

    def command(name, help):
        return subs.add_parser(name, help=help, description=help, allow_abbrev=False)

    devices = command("devices", "List vendor ordinals, PCI addresses and DRM nodes from sysfs")
    devices.add_argument("--backend", choices=BACKENDS)
    devices.add_argument("--live", action="store_true", help="also read NVML or Intel Sysman counters")
    rank = command("rank", "Rank kernels in a saved rocprof CSV or operations in a Radiance profile log")
    rank.add_argument("trace", type=Path)
    rank.add_argument("--format", choices=("rocprof-csv", "radiance"), default="rocprof-csv")
    rank.add_argument("--top", type=int, default=10)
    rank.add_argument("--agent", help="CSV Agent_Id or Device_Id")
    rank.add_argument("--rank", type=int, help="rank within a Radiance log")
    rank.add_argument("--source", type=Path, help="restrict to operations registered by this Radiance HIP file")
    rank.add_argument("--registry", type=Path, help="Radiance device row definitions (default sibling *_rows.cpp)")
    inspect = command("inspect", "Read a saved result offline")
    inspect.add_argument("path", type=Path, help="run directory or result.json")
    inspect.add_argument("--full", action="store_true", help="include individual trials and invocation details")
    summary = command("summarize", "Check repeatability and latency across matching saved comparisons offline")
    summary.add_argument("paths", type=Path, nargs="+", help="run directories or result.json files")
    summary.add_argument("--full", action="store_true", help="include all cases")
    catalogue = command("radiance-cases", "Index fixture operations, optionally matched to a profile and source file")
    catalogue.add_argument("paths", type=Path, nargs="+", help=".rkb files or directories of fixtures")
    catalogue.add_argument("--op", help="operation name prefix")
    catalogue.add_argument("--trace", type=Path, help="restrict to measured device operations in profile order")
    catalogue.add_argument("--rank", type=int, help="rank within the profile")
    catalogue.add_argument("--source", type=Path, help="restrict to directly registered operations")
    catalogue.add_argument("--registry", type=Path, help="Radiance device row definitions")
    catalogue.add_argument("--top", type=int, default=5, help="operations in compact output")
    catalogue.add_argument("--full", action="store_true", help="all matching operations and fixture paths")
    subset = command("radiance-slice", "Copy exact recorded cases and their reference outputs into a smaller fixture")
    subset.add_argument("--fixture", type=Path, required=True, help="original .rkb file")
    subset.add_argument("--op", required=True, help="exact operation name")
    subset.add_argument(
        "--where",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="match a recorded geometry parameter (repeatable)",
    )
    subset.add_argument("--limit", type=int, help="take only the first N matches in recorded order")
    subset.add_argument("--out", type=Path, required=True, help="new directory for subset.rkb and result.json")
    subset.add_argument("--dry-run", action="store_true")
    parity = command("radiance-parity", "Compare two saved diagnose.json files offline")
    parity.add_argument("baseline", type=Path)
    parity.add_argument("other", type=Path)
    review = command("radiance-review", "Join paired kernel, score and bench results for the same candidate offline")
    for name in ("replay", "score", "bench"):
        review.add_argument("--" + name, type=Path, required=True, help="paired result file or run directory")
    build = command(
        "radiance-build", "Recompile one edited HIP file and relink in isolation using a trusted Ninja build"
    )
    build.add_argument("--build", type=Path, required=True, help="original CMake/Ninja build folder")
    build.add_argument("--out", type=Path, required=True, help="new directory outside that build")
    build.add_argument("--library", required=True, help="kernel library without .so")
    build.add_argument("--edit", type=Path, required=True, help="edited .hip file with its original basename")
    build.add_argument("--reuse-device", action="store_true", help="verify unchanged GPU code for a host dispatch edit")
    build.add_argument("--dry-run", action="store_true")
    for action, help in (
        ("probe", "Verify the runtime sees exactly the requested devices in order under the guard"),
        ("verify", "Check one GPU against CPU answers. Write a local validation.json without uploading anything"),
        ("calibrate", "Measure selected cards in a fresh directory and leave existing profiles untouched"),
        ("run", "Check or compare trusted local workers that emit schema 1 JSON"),
        ("tune", "Compile, inspect and compare variants from a local tuning space with a worker"),
        ("radiance", "Check recorded operations, or compare one substituted Radiance kernel library"),
        ("radiance-model", "Run a single local Radiance graph offline without starting a server"),
    ):
        sub = command(action, help)
        sub.add_argument(
            "--device", required=True, help="Backend ordinal or full PCI address. Use commas for explicit AMD ranks"
        )
        sub.add_argument("--backend", choices=BACKENDS, help="restrict device selection to this GPU vendor")
        sub.add_argument("--expect-pci", help="also require these PCI addresses in order, separated by commas")
        sub.add_argument("--out", type=Path, help="new results directory (default runs/feedback/<unique-id>)")
        sub.add_argument(
            "--lock", type=Path, action="append", default=[], help="also take this advisory lock (repeatable)"
        )
        sub.add_argument(
            "--idle-mib", type=int, default=512, help="maximum residual VRAM before starting (default 512)"
        )
        sub.add_argument("--timeout", type=float, default=180, help="seconds per guarded invocation (default 180)")
        sub.add_argument("--dry-run", action="store_true", help="show the plan without locks, writes or GPU commands")
        if action == "verify":
            sub.prog = "gpu-lab verify"
            mode = sub.add_mutually_exclusive_group()
            mode.add_argument("--probe-only", action="store_true", help="check runtime identity without PyTorch")
            mode.add_argument("--performance", action="store_true", help="also calibrate this device")
            sub.epilog = "Set GPU_LAB_TORCH_PYTHON to the Python interpreter with GPU-enabled PyTorch."
        if action in {"calibrate", "verify"}:
            if standalone_calibration:
                sub.prog = "gpu-lab calibrate"
                sub.epilog = (
                    "Use 'gpu-lab devices' to select an idle, non-display card. "
                    "For the low-level HIP builder and profile updater see 'gpu-lab calibrate raw --help'."
                )
            sub.add_argument("--seconds", type=float, default=3, help="measurement duration per matrix type")
        if action not in {"run", "radiance", "radiance-model", "tune"}:
            continue
        sub.add_argument("--machine", type=Path, help="matching profile made by feedback calibrate")
        if action in {"radiance", "radiance-model"}:
            sub.add_argument(
                "--max-cases",
                type=int,
                default=1,
                help="runs per repeated kernel geometry in replay or capture, 0 for all (default 1)",
            )
        if action != "tune":
            sub.add_argument("--candidate", type=Path, help="candidate artifact to test against the baseline")
        sub.add_argument("--pairs", type=int, default=2, help="1..50 alternating pairs, need at least 2 for a verdict")
        sub.add_argument("--margin-pct", type=float, default=2, help="practical change threshold, percent (default 2)")
        if action == "tune":
            sub.add_argument("--space", type=Path, required=True, help="tune-search JSON")
            sub.add_argument("--baseline-id", required=True, help="valid candidate ID, e.g. candidate_0001")
            sub.add_argument(
                "--variant", action="append", help="candidate ID to compare (repeatable, default all valid others)"
            )
            sub.add_argument("--runner", type=Path, required=True, help="worker receiving the code object first")
            sub.add_argument("--arg", action="append", default=[], help="extra argv token, supports {PARAMETER}")
        elif action == "radiance-model":
            sub.add_argument("mode", choices=("capture", "record", "score", "bench", "profile"))
            sub.add_argument("--runtime", required=True, type=Path, help="rad-kbench for capture, radiance otherwise")
            sub.add_argument("--config", required=True, type=Path, help="one local model with a rank per selected card")
            sub.add_argument("--rank", type=int, help="profile rank, required for multi-rank profiles")
            sub.add_argument("--library", help="which device library --candidate replaces in bench or score")
            sub.add_argument("--corpus", type=Path, help="JSONL for diagnose (bench/profile) or kld-record (record)")
            sub.add_argument("--reference", type=Path, help="completed Radiance KLD reference directory for score")
            sub.add_argument(
                "--kld-top", type=int, default=0, help="record exact top K and tail mass, default full vocabulary"
            )
            sub.add_argument("--op", help="operation prefix to capture")
            sub.add_argument(
                "--trace", type=Path, help="choose the highest-time operation from a profile instead of --op"
            )
            sub.add_argument("--source", type=Path, help="focus --trace on this HIP file's direct registrations")
            sub.add_argument("--registry", type=Path, help="device row definitions (default sibling *_rows.cpp)")
            sub.add_argument("--kernels", help="capture plugin list including libref and any needed custom schemas")
            sub.add_argument("--oracle", help="name of an installed host reference plugin for capture")
            sub.add_argument("--max-tok", type=int, default=128, help="capture batch limit")
            sub.add_argument("--max-mib", type=int, default=512, help="maximum MiB per capture case")
            sub.add_argument("--threads", type=int, default=4, help="OpenMP threads for capture")
            sub.add_argument("--runs", type=int, default=3, help="measured runs per diagnose point")
            sub.add_argument("--tokens", type=int, default=32)
            sub.add_argument("--concurrency", type=sizes, default=[1, 4])
            sub.add_argument("--prefill", type=sizes, default=[1024])
            sub.add_argument("--top", type=int, default=5, help="operation count for profile")
        elif action == "run":
            sub.add_argument("--baseline", type=Path, required=True, help="baseline executable or input artifact")
            sub.add_argument("--runner", type=Path, help="executable called with the artifact as its first argument")
            sub.add_argument("--arg", action="append", default=[], help="one extra argument (repeatable, use --arg=-x)")
        else:
            sub.add_argument("--kbench", type=Path, required=True, help="path to a compatible rad-kbench executable")
            sub.add_argument("--home", type=Path, required=True, help="baseline radiance_home with kernels/")
            sub.add_argument("--fixture", type=Path, required=True, help="recorded .rkb fixture")
            sub.add_argument("--op", required=True, help="operation prefix")
            sub.add_argument(
                "--where",
                action="append",
                default=[],
                metavar="KEY=VALUE",
                help="judge latency only for these op, kernel or geometry fields (repeatable)",
            )
            sub.add_argument(
                "--library", help="require execution of this library (without .so), required for comparison"
            )
            sub.add_argument("--build", type=Path, help="existing Ninja build, used with --edit")
            sub.add_argument("--edit", type=Path, help="rebuild this edited HIP source before replay")
            sub.add_argument("--reuse-device", action="store_true", help="require a verified host-only edit")
            sub.add_argument("--warm-ms", type=int, default=200)
            sub.add_argument("--reps", type=int, default=10, help="6 or more timing batches")
            sub.add_argument("--flush-mib", type=int, default=128, help="cache flush buffer size in MiB")
            sub.add_argument("--max-mib", type=int, default=256, help="operand limit in MiB per case")
    return p


def validate(args):
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.idle_mib < 0:
        raise ValueError("need a positive finite timeout and nonnegative idle limit")
    if args.action in {"calibrate", "verify"} and (not math.isfinite(args.seconds) or args.seconds <= 0):
        raise ValueError("need a positive finite measurement duration")
    if args.action in ("run", "radiance", "radiance-model", "tune"):
        if not 1 <= args.pairs <= 50 or not 0 < args.margin_pct < 100:
            raise ValueError("need 1..50 pairs and a finite margin between 0 and 100 percent")
        if getattr(args, "max_cases", 1) < 0:
            raise ValueError("--max-cases cannot be negative")
    if args.action == "radiance-model" and (
        min(args.threads, args.max_mib, args.max_tok, args.top) < 1
        or args.tokens < 2
        or not 1 <= args.runs <= 100
        or args.kld_top < 0
        or min(args.prefill) < 16
    ):
        raise ValueError("invalid capacity, token, profile, run or capture settings")
    if args.action == "radiance":
        if bool(args.edit) != bool(args.build) or (args.reuse_device and not args.edit):
            raise ValueError("provide --edit and --build together for a rebuild")
        if args.edit and (args.candidate or not args.library):
            raise ValueError("a source edit requires --library and replaces --candidate")
        if args.reps < 6 or min(args.warm_ms, args.flush_mib, args.max_mib) < 1:
            raise ValueError("need at least 6 batches and positive warm, flush and operand limits")


def rerun(argv: list[str], pci: str) -> str:
    """Omit the single-use output directory and pin the selected PCI address."""
    parts = [str(ROOT / "bin/gpu-lab"), "feedback"]
    it = iter(argv)
    for arg in it:
        if arg == "--out":
            next(it)
        elif not arg.startswith("--out=") and arg != "--dry-run":
            parts.append(arg)
    if not any(a == "--expect-pci" or a.startswith("--expect-pci=") for a in argv):
        parts.extend(["--expect-pci", pci])
    # Record enough of the toolchain for an agent starting in a fresh shell.
    # Never serialize the environment wholesale, or override a caller's device masks.
    environment = [f"GPU_LAB_PYTHON={shlex.quote(sys.executable)}"]
    if rocm := os.environ.get("ROCM_PATH"):
        environment.append(f"ROCM_PATH={shlex.quote(rocm)}")
    tools = ["python3"]
    if argv[0] in {"tune", "calibrate"} or any(t.split("=")[0] == "--build" for t in argv):
        tools.extend(["hipcc", "llvm-readobj", "ninja"])
    prefixes = dict.fromkeys(str(Path(p).parent.absolute()) for tool in tools if (p := shutil.which(tool)))
    if prefixes:
        environment.append("PATH=" + shlex.quote(os.pathsep.join(prefixes)) + ':"$PATH"')
    return f"cd {shlex.quote(str(Path.cwd()))} && " + " ".join(environment) + " " + shlex.join(parts)


def compact(data):
    brief = {k: v for k, v in data.items() if k not in ("trials", "history", "inputs", "cases", "issues", "identity")}
    if "cases" in data:
        brief.update(case_count=len(data["cases"]), examples=data["cases"][:3])
    if data.get("issues"):
        brief["diagnostics"] = data["issues"][:3]
    return brief


def check_inputs(files):
    for name, original in files.items():
        if file_record(Path(original.get("input", original["path"]))) != original:
            raise ValueError(f"{name} changed during the run. Rebuild and rerun")


def identify_control(data, args, files):
    """Catch an identical build winning or losing on timing noise alone."""
    if "candidate" not in files:
        return
    if args.action == "radiance":
        base = args.library + ".so"
    elif args.action == "radiance-model":
        base = "kernels/" + args.library + ".so"
    else:
        base = "baseline"
    if files[base]["sha256"] == files["candidate"]["sha256"]:
        data["control"] = "identical artifacts"
        if data["verdict"] in ("improved", "regressed"):
            data["timing_verdict"] = data["verdict"]
            data.update(
                verdict="inconclusive", reason="identical artifacts showed a timing shift. Check noise or drift"
            )


def adapter(args, path, device):
    if args.action == "tune":
        from gpu_lab.feedback.sweep import Sweep

        return Sweep(args, path, device)
    if args.action == "radiance-model":
        from gpu_lab.radiance.feedback_model import Model

        return Model(args, path)
    if args.action == "radiance":
        from gpu_lab.radiance.feedback import Replay

        return Replay(args, path)
    if args.action == "run":
        return Worker(args)
    return None


def run(args, argv):
    started = time.monotonic()
    stamp = datetime.now(UTC)
    validate(args)
    inventory = discover(backend=args.backend) if args.backend else discover()
    group = select_group(inventory, args.device, args.expect_pci)
    device, *additional = group
    if additional and args.action == "verify":
        raise ValueError("verify requires one physical GPU")
    if device.backend != "amd" and args.action in {"radiance", "radiance-model", "tune"}:
        raise ValueError(f"feedback {args.action} requires the AMD HIP backend")
    if additional and (args.action in {"radiance", "tune"} or getattr(args, "mode", None) == "capture"):
        raise ValueError("kernel replay, capture and tuning require a single explicit GPU")
    session_id = stamp.strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:12]
    if args.out and args.out.is_symlink():
        raise ValueError("--out cannot be a symbolic link")
    # Keep the historical checkout location. A wheel's package directory can be read-only.
    base = Path.cwd() if ROOT == PACKAGE else ROOT
    path = (args.out or base / "runs/feedback" / session_id).resolve()
    session = Session(device, path, args.idle_mib, args.timeout, additional)
    args.selected_pci = session.pci
    compare = bool(getattr(args, "candidate", None) or getattr(args, "edit", None))
    machine = getattr(args, "machine", None)
    data = {
        "schema": 1,
        "action": args.action,
        "backend": device.backend,
        "started": stamp.isoformat(),
        "pci": session.pci,
        "ordinal": [d.ordinal for d in group] if additional else device.ordinal,
        "arch": session.arch,
        "rerun": rerun(argv, session.pci),
    }
    if not args.dry_run:
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
        data["result"] = str(path / "result.json")
    trials = []
    try:
        if args.action == "radiance" and args.edit:
            from gpu_lab.radiance.feedback_build import build_library

            source = args.build / "radiance_home/kernels" / (args.library + ".so")
            target = args.home / "kernels" / (args.library + ".so")
            if file_record(source)["sha256"] != file_record(target)["sha256"]:
                raise ValueError("Ninja library differs from the supplied baseline home")
            plan = argparse.Namespace(**{**vars(args), "out": path / "build", "expected_arch": device.arch})
            built = build_library(plan)
            data["build"] = built
            if args.dry_run:
                args.candidate = plan.out / (args.library + ".so")
            elif built.get("verdict") != "built":
                raise ValueError(built["reason"])
            else:
                args.candidate = Path(built["artifact"]["path"])
        workload = adapter(args, path, device)
        if args.action == "tune" and not args.dry_run:
            workload.build()
        files = dict(workload.files) if workload else {}
        if machine:
            files["machine"] = file_record(machine)
        data["inputs"] = files
        if args.action == "tune":
            data.update(scope="selected tuning space", order_per_variant=workload.order)
            trials = workload.trials
        elif args.action == "radiance-model":
            data.update(
                mode=args.mode,
                order=workload.order,
                model_file=workload.identity,
                library=args.library,
                scope="offline single-model " + args.mode,
            )
            trials = workload.trials
        elif workload:
            data["scope"] = "selected cases only"
            data["order"] = order(args.pairs, compare)
            if args.action == "radiance":
                data.update(op=args.op, library=args.library, where=workload.terms)
        if args.dry_run:
            data.update(verdict="planned", planned_directory=str(path), locks=list(map(str, args.lock)))
            if args.action == "tune":
                data.update(workload.plan())
            elif workload:
                data["commands"] = [workload.argv(arm, f"{i:02d}-{arm}") for i, arm in enumerate(data["order"], 1)]
            return data
        lock_start = time.monotonic()
        with reserve(device, args.lock, additional):
            data["lock_s"] = round(time.monotonic() - lock_start, 6)
            data["identity"] = session.probe()
            data["arch"] = session.arch
            if machine and verify_machine(machine, session.identity) != files["machine"]:
                raise ValueError("profile changed before testing")
            if args.action == "probe":
                data.update(verdict="verified", visible=session.identity["visible"])
                data.update({key: session.identity[key] for key in ("hip", "cuda", "level_zero") if key in session.identity})
            elif args.action == "calibrate":
                data.update(verdict="measured", **calibrate(session, args.seconds))
            elif args.action == "verify":
                from gpu_lab.hardware.validation import verify

                data.update(verify(session, args))
            elif args.action == "radiance-model":
                data.update(workload.evaluate(session))
                check_inputs(files)
            elif args.action == "tune":
                data.update(workload.run(session))
                check_inputs(files)
            else:
                for i, arm in enumerate(data["order"], 1):
                    label = f"{i:02d}-{arm}"
                    trial = workload.measure(session, label, arm)
                    save(path / label / "trial.json", trial.as_record())
                    trials.append(trial)
                    if trial.failures or trial.gaps:
                        break
                check_inputs(files)
                data.update(judge(trials, args.pairs, compare, args.margin_pct))
                if args.action == "radiance":
                    data.update(
                        max_cases=args.max_cases,
                        coverage=[
                            {
                                k: trial.evidence.get(k)
                                for k in ("device_checks", "host_checks", "guarded", "capped", "skipped")
                            }
                            for trial in trials
                        ],
                    )
            identify_control(data, args, files)
    except KeyboardInterrupt:
        data.update(verdict="interrupted", reason="interrupted before completion")
    except (ValueError, OSError, TypeError, KeyError, OverflowError, subprocess.TimeoutExpired) as exc:
        data.update(verdict="error", reason=str(exc))
    data.update(
        elapsed_s=round(time.monotonic() - started, 4),
        history=session.history,
        trials=[trial.as_record() for trial in trials],
    )
    if not args.dry_run:
        save(path / "result.json", data)
    return data


def dispatch(args, argv):
    if args.action == "radiance-review":
        from gpu_lab.radiance.feedback_review import review

        return review(args.replay, args.score, args.bench)
    if args.action == "summarize":
        from gpu_lab.feedback.summary import summarize

        result = summarize(args.paths)
        return result if args.full else compact(result)
    if args.action == "radiance-slice":
        from gpu_lab.radiance.feedback_cases import subset

        return subset(args)
    if args.action == "radiance-cases":
        from gpu_lab.radiance.feedback_cases import catalogue

        return catalogue(args)
    if args.action == "radiance-parity":
        from gpu_lab.radiance.feedback_parity import check_reports

        return check_reports(args.baseline, args.other)
    if args.action == "rank":
        from gpu_lab.feedback.rank import rank

        return rank(args)
    if args.action == "radiance-build":
        from gpu_lab.radiance.feedback_build import build_library

        return build_library(args)
    if args.action == "devices":
        inventory = discover(backend=args.backend) if args.backend else discover()
        return {"schema": 1, "devices": [d.public(live=args.live) for d in inventory]}
    if args.action == "inspect":
        path = args.path / "result.json" if args.path.is_dir() else args.path
        data = load_object(path)
        if data.get("schema") != 1 or "verdict" not in data:
            raise ValueError("expected a feedback result with schema 1")
        return data if args.full else compact(data)
    data = run(args, argv)
    return data if args.dry_run else compact(data)


def main(argv=None, *, standalone_calibration=False):
    argv = sys.argv[1:] if argv is None else argv
    try:
        args = parser(standalone_calibration=standalone_calibration).parse_args(argv)
        result = dispatch(args, argv)
        print(json.dumps(result, allow_nan=False))
        return EXIT.get(result.get("verdict"), 0)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, subprocess.TimeoutExpired) as exc:
        print(json.dumps({"schema": 1, "verdict": "error", "reason": str(exc)}))
        return 2


def interrupt(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    sys.exit(main())
