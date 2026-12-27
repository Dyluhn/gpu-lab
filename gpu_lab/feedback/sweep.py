"""Run guarded, known-answer comparisons for the existing tuning space format."""

from __future__ import annotations

import os
import string
from dataclasses import replace
from pathlib import Path

from gpu_lab.feedback.judge import judge, order
from gpu_lab.feedback.session import file_record, load_object, save
from gpu_lab.feedback.worker import parse_worker
from gpu_lab.safety.lds_check import lds_limit_for
from gpu_lab.tuning.compile_search import compile_and_check_variant
from gpu_lab.tuning.search_space import enumerate_search_space, load_search_space


def for_device(space, arch):
    command = list(space.compile_command)
    if Path(command[0]).name not in {"hipcc", "amdclang++", "clang++"}:
        raise ValueError("feedback tune expects a direct HIP compiler invocation")
    flags = [v for v in command if v.startswith(("--offload-arch", "--amdgpu-target"))]
    expected = "--offload-arch=" + arch
    if flags and flags != [expected]:
        raise ValueError(f"tuning space has a conflicting target. Expected {expected}")
    if not flags:
        command.insert(1, expected)
    return replace(space, compile_command=command, max_lds_bytes=min(space.max_lds_bytes, lds_limit_for(arch)))


class Sweep:
    def __init__(self, args, out, device):
        self.args = args
        self.out = out
        self.arch = device.arch
        self.runner = args.runner.resolve(strict=True)
        if not self.runner.is_file() or not os.access(self.runner, os.X_OK):
            raise ValueError("expected an executable --runner")
        self.space = for_device(load_search_space(args.space), self.arch)
        for arg in args.arg:
            for _, name, spec, conversion in string.Formatter().parse(arg):
                if name is not None and (name not in self.space.parameters or spec or conversion):
                    raise ValueError(f"unknown or unsupported runner placeholder {name}")
        valid, rejected = enumerate_search_space(self.space)
        self.rejected = [{"id": c.candidate_id, "constraint": why} for c, why in rejected]
        choices = {c.candidate_id: c for c in valid}
        baseline = args.baseline_id
        if baseline not in choices:
            raise ValueError(f"invalid or rejected baseline {baseline}")
        selected = args.variant or [k for k in choices if k != baseline]
        if (
            not selected
            or baseline in selected
            or len(set(selected)) != len(selected)
            or any(k not in choices for k in selected)
        ):
            raise ValueError("select distinct valid candidates other than the baseline")
        self.selected = [baseline, *selected]
        self.choices = {name: choices[name] for name in self.selected}
        self.files = {
            "space": file_record(args.space),
            "source": file_record(self.space.source),
            "runner": file_record(self.runner),
        }
        self.trials = []
        self.order = order(args.pairs, True)

    def argv(self, name):
        fields = self.choices[name].parameters
        return [
            str(self.runner),
            str(self.out / "objects" / (name + ".o")),
            *[arg.format_map(fields) for arg in self.args.arg],
        ]

    def plan(self):
        return {
            "baseline": self.selected[0],
            "variants": self.selected[1:],
            "rejected": self.rejected,
            "compile_template": self.space.compile_command,
            "order_per_variant": self.order,
            "commands": {name: self.argv(name) for name in self.selected},
        }

    def build(self):
        env = dict(os.environ, ROCR_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
        compiled = {}
        for name, variant in self.choices.items():
            item = compile_and_check_variant(
                self.space, variant, self.out / "objects", env=env, timeout=self.args.timeout, target=self.arch
            )
            compiled[name] = item.to_dict()
            save(self.out / "compilation.json", compiled)
            if item.compile_status != "PASS" or item.lds_status != "PASS":
                raise ValueError(f"{name} failed compilation or inspection: {item.error_message[:500]}")
            self.files[name] = file_record(Path(item.output_object))

    def run(self, session):
        results, reference = [], None
        for candidate in self.selected[1:]:
            trials = []
            for i, arm in enumerate(self.order, 1):
                name = self.selected[0] if arm == "baseline" else candidate
                label = f"{candidate}-{i:02d}-{arm}"
                folder = session.run(label, self.argv(name))
                trial = parse_worker(load_object(folder / "stdout.log"), session.device.pci, arm)
                trial.evidence["variant"] = name
                signature = {case.key: case.reference for case in trial.cases}
                if reference is None:
                    reference = signature
                elif signature != reference and not trial.failures:
                    trial.gaps.append("case set or reference changed during sweep")
                save(folder / "trial.json", trial.as_record())
                self.trials.append(trial)
                trials.append(trial)
                if trial.failures or trial.gaps:
                    break
            verdict = judge(trials, self.args.pairs, True, self.args.margin_pct)
            save(self.out / (candidate + ".json"), verdict)
            results.append(
                {
                    "variant": candidate,
                    "parameters": self.choices[candidate].parameters,
                    "verdict": verdict["verdict"],
                    "reason": verdict["reason"],
                    "example": verdict["cases"][:1],
                }
            )
            if trials[-1].arm == "baseline" and (trials[-1].failures or trials[-1].gaps):
                break
        statuses = {r["verdict"] for r in results}
        priority = ("failed", "incomplete", "regressed", "inconclusive", "improved", "within_margin")
        return {
            "verdict": next(v for v in priority if v in statuses),
            "baseline": self.selected[0],
            "rejected": self.rejected,
            "comparisons": results,
            "reason": "each variant compared to the fixed baseline",
        }
