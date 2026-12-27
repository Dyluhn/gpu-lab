"""Price the same unit of work under several calibrated assumptions. Estimates never earn a win."""

from __future__ import annotations

from dataclasses import asdict

from gpu_lab.perf.judge import exact
from gpu_lab.perf.suite import (
    fields,
    file_hash,
    integer,
    key,
    label,
    metrics,
    positive,
    require,
)
from gpu_lab.sol.ceilings import load_ceilings
from gpu_lab.sol.model import sol, workload_from_options

IDEAS = {
    "memory": "Check bytes moved, weight reuse and cache traffic. Compare a fused read against the same answers.",
    "compute": "Compare calibrated matrix paths and tile choices. Check numerical error on every workload.",
    "link": "Measure communication separately. Test fewer collectives or overlap before increasing compute.",
    "host": "Check host transfers and staging. Test residency or a smaller transfer.",
    "dispatch": "Count launches in the trace. Test fusion or graph replay with the same work.",
}
DEMANDS = {"bytes", "flops", "link_bytes", "host_bytes"}
SHAPE = {"batch", "phase", "context", "chunk", "tp", "spec_depth", "bits"}


def price(ceilings, shape, spec):
    dtype = label(spec["compute_dtype"], "compute_dtype")
    if "graph" in spec:
        require(
            type(spec["graph"]) is bool and "dispatches" in spec, "graph requires a dispatch count and a flag"
        )
    if "dispatches" in spec:
        integer(spec["dispatches"], 0, 10**9, "dispatches")
    if shape is not None:
        for k in ("batch", "context", "chunk", "spec_depth", "tp"):
            if k in spec:
                integer(spec[k], int(k != "spec_depth"), 10**9, k)
        bits = spec.get("bits", {})
        require(isinstance(bits, dict), "bits must name tensor classes")
        f = sol(shape, bits, ceilings, workload_from_options(spec))
        demands = {
            "bytes": sum(map(exact, (*f.weight_bytes.values(), *f.cache_bytes.values()))),
            "flops": sum(map(exact, (f.matmul_flops, f.attention_flops, f.indexer_flops))),
            "link_bytes": exact(f.link_bytes),
            "host_bytes": exact(f.host_bytes),
        }
    else:
        demands = {k: exact(positive(spec.get(k, 0), k, zero=True)) for k in DEMANDS}
    rates, used = {}, {}
    for field, resource, metric, scale in (
        ("bytes", "memory", "stream_gbps", 10**6),
        ("flops", "compute", "matrix_tflops." + dtype, 10**9),
        ("link_bytes", "link", "link_gbps", 10**6),
        ("host_bytes", "host", "host_to_device_gbps", 10**6),
    ):
        if work := demands[field]:
            used[metric] = ceilings.need(metric)
            rates[resource] = (work, exact(used[metric].value) * scale)
    if count := spec.get("dispatches", 0):
        metric = "graph_dispatch_us" if spec.get("graph") else "dispatch_us"
        used[metric] = ceilings.need(metric)
        rates["dispatch"] = (exact(count), 1000 / exact(used[metric].value))
    costs = {k: work / rate for k, (work, rate) in rates.items()}
    require(costs, "a modeled step must have positive demand")
    return costs, used, rates


def alternatives(ceilings, shape, spec, variants, allowed, allow_graph):
    """Automatic alternatives change one calibrated knob at a time."""
    old = spec["compute_dtype"]
    for metric in sorted(ceilings.values):
        if not metric.startswith("matrix_tflops."):
            continue
        dtype = metric.split(".", 1)[1]
        if dtype != old and (allowed is None or dtype in allowed) and (shape is not None or spec.get("flops")):
            yield "matrix " + dtype, {"compute_dtype": dtype}
    if (
        allow_graph
        and spec.get("dispatches")
        and not spec.get("graph")
        and "graph_dispatch_us" in ceilings.values
    ):
        yield "graph replay", {"graph": True}
    for name, changes in variants.items():
        key(name)
        require(changes and name != "current", f"empty or reserved alternative {name}")
        fields(
            changes,
            set(),
            {"compute_dtype", "graph", "dispatches"} | ({"bits"} if shape else DEMANDS),
            name=name,
        )
        yield name, changes


def prepare_models(root, cfg):
    from gpu_lab.modelshape import load_shape

    calibration = cfg.get("calibration")
    fields(
        calibration,
        {"machine", "compute_dtype"},
        {"config", "card", "engine_dtypes", "graph_replay"},
        name="calibration",
    )
    machine = root / label(calibration["machine"], "machine")
    if "card" in calibration:
        label(calibration["card"], "card")
    ceilings = load_ceilings(machine, card=calibration.get("card"))
    allowed = calibration.get("engine_dtypes")
    if allowed is not None:
        require(
            isinstance(allowed, list)
            and allowed
            and all(isinstance(k, str) and k for k in allowed)
            and len(set(allowed)) == len(allowed),
            "engine_dtypes must list distinct supported compute types",
        )
    allow_graph = calibration.get("graph_replay", True)
    require(type(allow_graph) is bool, "graph_replay must be a boolean")
    hashes = {"machine": file_hash(machine)}
    shape = None
    if "config" in calibration:
        path = root / label(calibration["config"], "config")
        shape = load_shape(path)
        hashes["config"] = file_hash(path)
    models = {}
    for name, w in cfg["workloads"].items():
        if "model" not in w:
            continue
        require("step_ms" in metrics(w), f"{name} needs a like-for-like step_ms measurement for modeling")
        model = w["model"]
        auto = isinstance(model, dict) and "phase" in model
        fields(
            model,
            {"phase", "batch", "context"} if auto else set(),
            {"compute_dtype", "graph", "dispatches"} | (SHAPE if auto else DEMANDS),
            name=f"{name}.model",
        )
        require(not auto or shape is not None, "step models with a phase require calibration.config")
        require(
            "card" not in calibration or model.get("tp", 1) == 1, "a single card cannot price multiple ranks"
        )
        spec = {"compute_dtype": calibration["compute_dtype"], **model}
        model_shape = shape if auto else None
        variants = w.get("variants", {})
        require(
            isinstance(variants, dict) and len(variants) <= 32,
            "expected at most 32 named variants per workload",
        )
        prices = []
        for title, diff in [
            ("current", {}),
            *alternatives(ceilings, model_shape, spec, variants, allowed, allow_graph),
        ]:
            recipe = {**spec, **diff}
            require(allowed is None or recipe["compute_dtype"] in allowed, "compute type outside engine_dtypes")
            require(allow_graph or not recipe.get("graph"), "engine disables graph replay")
            if "bits" in diff:
                require(isinstance(diff["bits"], dict), "bits must be a table")
                recipe["bits"] = {**spec.get("bits", {}), **diff["bits"]}
            costs, used, rates = price(ceilings, model_shape, recipe)
            floor = max(costs.values())
            prices.append(
                {
                    "name": title,
                    "floor_ms": positive(float(floor), "floor"),
                    "floor_exact": str(floor),
                    "changes": diff,
                    "bound": max(costs, key=costs.get),
                    "resources_ms": {k: float(v) for k, v in costs.items()},
                    "resource_inputs": {k: {"work": str(a), "per_ms": str(b)} for k, (a, b) in rates.items()},
                    "ceilings": {k: asdict(v) for k, v in used.items()},
                }
            )
        base, *options = prices
        for option in options:
            option["floor_reduction_pct"] = float(
                100 * (1 - exact(option["floor_exact"]) / exact(base["floor_exact"]))
            )
        models[name] = {
            "workload": name,
            "engine_dtypes": allowed,
            "graph_replay": allow_graph,
            "current": base,
            "idea": IDEAS[base["bound"]],
            "alternatives": sorted(options, key=lambda o: exact(o["floor_exact"])),
        }
    require(models, "calibration needs at least one modeled step")
    return models, hashes


def estimates(models, rows):
    """Use reference step time only. Client latency, throughput and device step times are distinct."""
    observed = {r["workload"]: r for r in rows if r["metric"] == "step_ms"}
    results = []
    for name, item in models.items():
        if name not in observed:
            continue
        measured = observed[name]
        ms = exact(measured["baseline_exact"])
        budget = exact(measured["budget_exact"])
        floor = exact(item["current"]["floor_exact"])
        result = {
            **item,
            "candidate_ms": measured["candidate"],
            "measured_ms": float(ms),
            "measured_exact": str(ms),
            "consistent": ms >= floor,
        }
        result.update(
            budget_ms=float(budget),
            budget_exact=str(budget),
            exceeds_budget=floor > budget,
            obstacles={
                k: float(100 * (1 - budget / cost))
                for k, inp in item["current"]["resource_inputs"].items()
                if (cost := exact(inp["work"]) / exact(inp["per_ms"])) > budget
            },
        )
        result["alternatives"] = [
            {**a, "exceeds_budget": exact(a["floor_exact"]) > budget} for a in item["alternatives"]
        ]
        if ms >= floor:
            result.update(
                gap_ms=float(ms - floor),
                efficiency_pct=float(100 * floor / ms),
                ceiling_speedup=float(ms / floor),
            )
        else:
            result["idea"] = (
                "The measured step is below its modeled floor. Check the unit of work and calibration."
            )
        results.append(result)
    return sorted(results, key=lambda v: v.get("gap_ms", -1), reverse=True)


def opportunities(plan, models):
    """Join like-named recipes. Missing coverage cannot count as a lower cost."""
    by_path = {}
    for item in models:
        if not item.get("consistent", True):
            continue
        name = item["workload"]
        current = exact(item["current"]["floor_exact"])
        for option in item["alternatives"]:
            path = by_path.setdefault(
                option["name"],
                {
                    "name": option["name"],
                    "lower": [],
                    "unchanged": [],
                    "higher": [],
                    "over_budget": [],
                },
            )
            cost = exact(option["floor_exact"])
            path["lower" if cost < current else "higher" if cost > current else "unchanged"].append(name)
            if option.get("exceeds_budget"):
                path["over_budget"].append(name)
    for path in by_path.values():
        priced = {*path["lower"], *path["higher"], *path["unchanged"]}
        path["unpriced"] = [name for name in plan["workloads"] if name not in priced]
        path["lower_targets"] = [
            name
            for name in plan["targets"]
            if name in path["lower"] and plan["workloads"][name]["metric"] == "step_ms"
        ]
    return sorted(
        by_path.values(),
        key=lambda v: (
            -len(v["lower_targets"]),
            len(v["over_budget"]),
            len(v["higher"]),
            -len(v["lower"]),
            v["name"],
        ),
    )
