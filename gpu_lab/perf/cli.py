"""Screen an edit, compare all protected workloads or review accepted gains."""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
from pathlib import Path

from gpu_lab.feedback.session import load_object
from gpu_lab.perf import store
from gpu_lab.perf.gaps import opportunities
from gpu_lab.perf.paired import prepare_source
from gpu_lab.perf.runner import run, selection
from gpu_lab.perf.suite import load, require


def parser():
    p = argparse.ArgumentParser(prog="gpu-lab perf", description=__doc__, allow_abbrev=False)
    actions = p.add_subparsers(dest="action", required=True)
    for command, help_text in (
        ("plan", "Show the pinned workload contract and modeled alternatives offline"),
        ("screen", "Measure one pair per selected workload without updating the winner"),
        ("check", "Require all gains and protections, then update the persistent report"),
        ("status", "Read the last accepted full result without benchmarking"),
        ("prove", "Rebuild and check an accepted comparison with Lean"),
    ):
        s = actions.add_parser(command, help=help_text, description=help_text, allow_abbrev=False)
        s.add_argument("project", nargs="?", type=Path, default=Path("."), help="directory or performance.toml")
        if command != "plan":
            s.add_argument("--store", type=Path, help="history directory (default PROJECT/runs/performance)")
        if command in {"screen", "check", "plan"}:
            s.add_argument("--goal", help="a declared group whose primary metrics must all improve")
        if command in {"screen", "check"}:
            s.add_argument(
                "--candidate", type=Path, required=True, help="paired JSON or candidate engine profile"
            )
            s.add_argument("--build", help="build label for a live engine")
            s.add_argument("--dry-run", action="store_true", help="preflight without execution or writing")
        if command == "check":
            s.add_argument("--lean", action="store_true", help="require Lean verification before acceptance")
        if command == "screen":
            s.add_argument("--only", action="append", help="select a workload by name, repeatable")
        if command == "plan":
            s.add_argument(
                "--lean", action="store_true", help="check resource costs and the ranked alternatives"
            )
        if command in {"plan", "prove"}:
            s.add_argument("--save", type=Path, help="create a new standalone Lean file on success")
        formats = s.add_mutually_exclusive_group()
        formats.add_argument("--json", action="store_true", help="one machine-readable result")
        if command in {"check", "screen", "status"}:
            formats.add_argument("--brief", action="store_true", help="compact JSON for agent feedback")
        if command in {"check", "screen"}:
            formats.add_argument("--events", action="store_true", help="flush JSON Lines during measurement")
    return p


def brief(data):
    if "rows" not in data:
        return data
    keep = (
        "schema",
        "verdict",
        "exit_code",
        "reason",
        "next_action",
        "candidate",
        "mode",
        "directory",
        "report",
        "promoted",
        "untested",
        "elapsed_ms",
        "first_blocker",
    )
    result = {k: data[k] for k in keep if k in data}
    result["proof"] = data["proof"]["status"]
    result["goal"] = data["plan"]["goal"]
    result["synthetic"] = data["plan"]["synthetic"]
    result["metrics"] = {
        r["key"]: {
            "status": r["status"],
            "target": r["target"],
            "direction": r["direction"],
            "actual": r["candidate"],
            "budget": r["budget"],
            "gain_pct": round(r["gain_pct"], 5),
            "worst_pct": round(r["worst_pct"], 5),
            "need_pct": r["required_pct"],
        }
        for r in data["rows"]
    }
    result["gaps"] = [
        {
            "workload": e["workload"],
            "bound": e["current"]["bound"],
            "gap_ms": e.get("gap_ms"),
            "budget_ms": e["budget_ms"],
            "obstacles": e["obstacles"] if e["consistent"] else {},
            "next": e["alternatives"][0]["name"]
            if e["consistent"]
            and e["alternatives"]
            and not e["alternatives"][0]["exceeds_budget"]
            and e["alternatives"][0]["floor_reduction_pct"] > 0
            else e["idea"],
        }
        for e in data["estimates"]
    ]
    if data.get("opportunities"):
        top = data["opportunities"][0]
        result["modeled_path"] = {
            k: top[k] for k in ("name", "lower_targets", "higher", "over_budget", "unpriced")
        }
    return result


def emit(event, **data):
    print(json.dumps({"event": event, **data}, allow_nan=False, separators=(",", ":")), flush=True)


def inspect(suite, root, args):
    require(root.is_dir(), "no performance history yet")
    with store.locked(root):
        state = store.state_of(suite, root)
        result = store.current(root, state, repair=True)
        require(result is not None, "no accepted result yet")
        folder = root / "attempts" / result["attempt"]
        if args.action == "status":
            return {
                **result,
                "promoted": False,
                "directory": str(folder),
                "history": state["history"],
                "report": str(root / "report.html"),
            }
        from gpu_lab.perf import proof

        # Never run code from a report. Rebuild a numeric certificate from the trusted template.
        plan = suite.describe(result["plan"]["goal"])
        require(plan == result["plan"], "saved contract differs from the current suite")
        program = proof.program(
            result["plan"], load_object(folder / "measurements.json"), result["anchors"], result["estimates"]
        )
        checked = proof.verify(program)
        if args.save:
            with args.save.open("x", encoding="utf-8") as stream:
                stream.write(program)
        return {
            "schema": 1,
            "verdict": "proved",
            "exit_code": 0,
            "attempt": result["attempt"],
            "proof": checked,
        }


def execute(args):
    suite = load(args.project)
    if args.action == "plan":
        result = {**suite.describe(args.goal), "verdict": "planned", "exit_code": 0, "models": suite.models}
        result["opportunities"] = opportunities(result, suite.models.values())
        if args.lean or args.save:
            from gpu_lab.perf import proof

            source = proof.model_program(suite.models)
            result["proof"] = proof.verify(source, proof.MODEL_THEOREM)
            if args.save:
                with args.save.open("x", encoding="utf-8") as f:
                    f.write(source)
        return result
    root = args.store.absolute() if args.store else suite.root / "runs/performance"
    if args.action in {"status", "prove"}:
        return inspect(suite, root, args)
    screen = args.action == "screen"
    goal = suite.target(args.goal)
    selected = selection(suite, goal, screen, getattr(args, "only", None))
    candidate = args.candidate.resolve(strict=True)
    source = prepare_source(suite, candidate, selected, screen, args.build, goal=goal)
    require(source.label != suite.cfg["baseline"], "candidate and baseline must have different build IDs")
    if args.dry_run:
        store.state_of(suite, root)
        return {
            **suite.describe(goal),
            "verdict": "planned",
            "candidate": source.label,
            "mode": args.action,
            "selected": selected,
            "exit_code": 0,
        }
    return run(
        suite,
        source,
        root=root,
        goal=goal,
        selected=selected,
        screen=screen,
        lean=getattr(args, "lean", False),
        emit=emit if args.events else None,
    )


def plain(data):
    out = [f"{data['verdict'].upper()}   {data.get('reason') or data.get('name') or data.get('attempt', '')}"]
    if data.get("plan", data).get("synthetic"):
        out.append("Synthetic example · for the walkthrough only.")
    if data["verdict"] == "planned":
        out.append("Suite SHA-256  " + data["suite_sha256"])
        for k in data.get("selected", data["workloads"]):
            out.append(
                f"  {k}  {data['workloads'][k]['metric']}  {'target' if k in data['targets'] else 'protect'}"
            )
        for k, item in data.get("models", {}).items():
            base = item["current"]
            out.append(f"  {k} modeled {base['floor_ms']:.5g} ms · {base['bound']} bound")
            for option in item["alternatives"]:
                out.append(
                    f"    {option['name']}  {option['floor_ms']:.5g} ms · "
                    f"{option['floor_reduction_pct']:+.3g}% floor reduction"
                )
        for path in data.get("opportunities", []):
            out.append(
                f"  {path['name']} lowers {len(path['lower_targets'])} of {len(data['targets'])} target floors"
                f" · higher on {len(path['higher'])} · unpriced on {len(path['unpriced'])}"
            )
    for r in data.get("rows", []):
        out.append(
            f"  {r['key']}  {r['status']}  {r['baseline']:.5g} → {r['candidate']:.5g}  "
            f"gain {r['gain_pct']:+.3g}%  worst {r['worst_pct']:+.3g}%  need {r['required_pct']:+.3g}%"
        )
    for gap in brief(data).get("gaps", []):
        value = f"{gap['gap_ms']:.4g} ms" if gap["gap_ms"] is not None else "inconsistent"
        out.append(f"  {gap['workload']}  modeled gap {value} · {gap['bound']} bound · {gap['next']}")
    if "directory" in data:
        out.extend((data["next_action"], f"Attempt  {data['directory']}/report.html"))
    if data.get("report"):
        out.append(f"Best  {data['report']}")
    if data.get("proof", {}).get("status") == "proved":
        out.append(
            "Lean checked the modeled costs and ranking."
            if data["verdict"] == "planned"
            else "Lean checked the recorded comparisons and conditional bounds."
        )
    return "\n".join(out)


def interrupt(_sig, _frame):
    raise KeyboardInterrupt


def main(argv=None):
    args = parser().parse_args(argv)
    prior = signal.signal(signal.SIGTERM, interrupt)
    try:
        data = execute(args)
    except KeyboardInterrupt:
        data = {"schema": 1, "verdict": "interrupted", "exit_code": 130, "reason": "interrupted"}
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        ArithmeticError,
        RecursionError,
        subprocess.SubprocessError,
    ) as e:
        data = {"schema": 1, "verdict": "error", "exit_code": 2, "reason": str(e)}
    finally:
        signal.signal(signal.SIGTERM, prior)
    if getattr(args, "events", False):
        emit("result", **brief(data))
    elif args.json or getattr(args, "brief", False):
        print(json.dumps(data if args.json else brief(data), allow_nan=False, separators=(",", ":")))
    else:
        print(plain(data), file=sys.stderr if data["exit_code"] == 2 else sys.stdout)
    return data["exit_code"]
