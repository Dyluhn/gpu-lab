"""Emit only typed numeric literals and fixed syntax into a self-contained Lean certificate."""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from gpu_lab.perf.judge import exact
from gpu_lab.perf.suite import metrics, require, thresholds

VERSION = "4.34.1"
THEOREM = "GpuLab.performanceCertificate"
MODEL_THEOREM = "GpuLab.modelCertificate"


def lean_binary():
    home = Path(os.environ.get("ELAN_HOME", Path.home() / ".elan"))
    path = home / "toolchains" / f"leanprover--lean4---v{VERSION}" / "bin/lean"
    if path.is_file():
        return str(path.absolute())
    # An elan shim may fetch its default toolchain. Require an installed compiler.
    binary = shutil.which("lean")
    if binary:
        exe = Path(binary).absolute()
        shim = exe.with_name("elan")
        if not shim.is_file() or not shim.samefile(exe):
            return str(exe)
    raise ValueError(f"Lean {VERSION} required. Install leanprover/lean4:v{VERSION} with elan.")


def check_version():
    binary = lean_binary()
    with tempfile.TemporaryDirectory(prefix="gpu-lab-lean-") as cwd:
        version = subprocess.run(
            [binary, "--short-version"], text=True, capture_output=True, timeout=15, check=False, cwd=cwd
        )
    require(version.returncode == 0 and version.stdout.strip() == VERSION, f"expected Lean {VERSION}")
    return binary


def ratio(x):
    v = exact(x)
    require(v >= 0, "negative certificate value")
    return f"⟨{v.numerator},{v.denominator}⟩"


def items(seq):
    return "[" + ",".join(seq) + "]"


def flag(v):
    require(type(v) is bool, "expected a boolean")
    return "true" if v else "false"


def price_gap(gap, cell=None):
    prices = [gap["current"], *gap["alternatives"]]
    unit = math.lcm(
        exact(gap.get("measured_exact", 0)).denominator, exact(gap.get("budget_exact", 0)).denominator
    )
    for p in prices:
        for values in p["resource_inputs"].values():
            unit = math.lcm(unit, (exact(values["work"]) / exact(values["per_ms"])).denominator)

    def ticks(value):
        n = exact(value) * unit
        require(n >= 0 and n.denominator == 1, "invalid tick conversion")
        return int(n)

    def price(p):
        values = []
        for data in p["resource_inputs"].values():
            work, rate = exact(data["work"]), exact(data["per_ms"])
            values.append(f"⟨{ratio(work)},{ratio(rate)},{ticks(work / rate)}⟩")
        return f"⟨{items(values)},{ticks(p['floor_exact'])}⟩"

    current = gap["current"]
    if "measured_exact" not in gap:
        return f"⟨{unit},{price(current)},{items(map(price, prices[1:]))}⟩"
    require(type(cell) is int and cell >= 0, "a gap must name a measured step")
    budget = ticks(gap["budget_exact"])
    ms = ticks(gap["measured_exact"])
    available = max(0, ms - ticks(current["floor_exact"]))
    return f"⟨{cell},{unit},{price(current)},{ms},{available},{flag(gap['consistent'])},{budget},{items(map(price, prices[1:]))}⟩"


def model_program(models):
    require(models, "no calibrated models to prove")
    template = Path(__file__).with_name("Performance.lean").read_text(encoding="utf-8")
    return (
        template
        + f"""
namespace GpuLab
set_option maxRecDepth 16384
set_option maxHeartbeats 8000000
def menus : List Menu := {items(map(price_gap, models.values()))}
theorem modelCertificate : Modeled menus := by
  apply priceModels
  decide +kernel
#print axioms modelCertificate
end GpuLab
"""
    )


def program(plan, measurements, anchors, gaps):
    """Derive the numeric obligations directly from the measured arms, independently of the Python verdict."""
    expected, cells, steps = [], [], {}
    n = plan["pairs"]
    require(type(n) is int and 2 <= n <= 50, "invalid proof pair count")
    for name, w in plan["workloads"].items():
        pairs = measurements[name]
        require(len(pairs) == n, "incomplete proof coverage")
        for m in metrics(w):
            i = len(cells)
            if m == "step_ms":
                steps[name] = i
            high = flag(plan["directions"][m] == "higher")
            targeted = name in plan["targets"] and w["metric"] == m
            target = flag(targeted)
            gain, loss = thresholds(plan, name, m)
            margin = exact(gain if targeted else loss) / 100
            expected.append(f"({i},{target},{high},{margin.numerator},{margin.denominator})")
            prior = anchors.get(name + "." + m)
            history = (
                "some ⟨" + ",".join(ratio(prior[k]) for k in ("baseline", "best", "absolute")) + "⟩"
                if prior
                else "none"
            )
            base = [exact(p["baseline"]["metrics"][m]) for p in pairs]
            values = []
            for pair, before in zip(pairs, base, strict=True):
                after = exact(pair["candidate"]["metrics"][m])
                values.append(
                    f"⟨{ratio(before)},{ratio(after)},{ratio(pair['baseline']['error'])},"
                    f"{ratio(pair['candidate']['error'])}⟩"
                )
            cells.append(
                f"⟨{i},{target},{high},{ratio(margin)},{history},{ratio(w['max_error'])},{items(values)}⟩"
            )
    priced = [price_gap(g, steps[g["workload"]]) for g in gaps]
    drift = ratio(exact(plan["max_drift_pct"]) / 100)
    template = Path(__file__).with_name("Performance.lean").read_text(encoding="utf-8")
    return (
        template
        + f"""
namespace GpuLab
set_option maxRecDepth 16384
set_option maxHeartbeats 8000000
def policy : Policy := ⟨{n},{drift},{items(expected)}⟩
def observations : List Cell := {items(cells)}
def estimates : List Gap := {items(priced)}

theorem performanceCertificate : Certified policy observations estimates := by
  apply certify
  · decide +kernel
  · decide +kernel

#print axioms performanceCertificate
end GpuLab
"""
    )


def verify(source, theorem=THEOREM):
    audit = f"'{theorem}' depends on axioms: [propext, Quot.sound]"
    binary = check_version()
    with tempfile.TemporaryDirectory(prefix="gpu-lab-lean-") as cwd:
        result = subprocess.run(
            [binary, "-DwarningAsError=true", "--stdin"],
            input=source,
            text=True,
            capture_output=True,
            check=False,
            timeout=60,
            cwd=cwd,
        )
    require(
        result.returncode == 0 and result.stdout.strip() == audit, "Lean did not certify the performance claims"
    )
    return {
        "status": "proved",
        "version": VERSION,
        "theorem": theorem,
        "sha256": hashlib.sha256(source.encode()).hexdigest(),
        "axioms": ["propext", "Quot.sound"],
    }
