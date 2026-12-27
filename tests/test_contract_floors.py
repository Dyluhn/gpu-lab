"""The SOL adapter: floors equal what bin/sol-model computes for the same inputs, bad inputs are refused before any
measuring, and the model's context edges come out of config.json."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpu_lab.contract.engine.env import Env, Facts
from gpu_lab.contract.engine.floors import Projection, floor_parts, make_floor, model_edges, native_context
from gpu_lab.modelshape import ShapeError, load_shape
from gpu_lab.sol import CeilingError, Workload, load_ceilings, sol
from gpu_lab.sol.model import WorkloadError

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "tests" / "fixtures" / "configs"
MACHINE = ROOT / "tests" / "fixtures" / "machine" / "machine.json"
DENSE = CONFIGS / "llama-3.1-8b.json"


def sol_model_json(*args: str) -> dict:
    out = subprocess.run([str(ROOT / "bin" / "sol-model"), "--config", str(DENSE), "--machine", str(MACHINE),
                          "--compute-dtype", "fp16", "--json", *args], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_decode_floor_at_batch_1_equals_sol_model():
    floor = make_floor(DENSE, MACHINE, {}, "fp16")
    printed = sol_model_json("--phase", "decode", "--batch", "1", "--context", "4096")
    assert floor("decode", 1, 4096, 1)["floor_ms"] == pytest.approx(printed["floors"]["floor_ms"], rel=1e-12)


def test_prefill_floor_with_bits_and_tp_equals_sol_model():
    floor = make_floor(DENSE, MACHINE, {"attention": 4.0, "dense_mlp": 4.0}, "fp16", tp=2)
    printed = sol_model_json("--phase", "prefill", "--batch", "1", "--context", "2049", "--tp", "2",
                             "--bits", "attention=4", "dense_mlp=4")
    parts, printed = floor("prefill", 1, 2049, 2049), printed["floors"]
    for key in ("floor_ms", "memory_ms", "compute_ms", "link_ms", "host_ms"):
        assert parts[key] == pytest.approx(printed[key], rel=1e-12), key
    assert (parts["bound"], parts["dispatch_ms"]) == (printed["bound"], printed["dispatch_ms"])
    assert parts["link_ms"] > 0 and parts["floor_serial_ms"] == pytest.approx(
        max(printed["memory_ms"], printed["compute_ms"]) + printed["link_ms"] + printed["host_ms"], rel=1e-12)


def test_the_serial_floor_adds_link_and_host_to_the_larger_of_memory_and_compute():
    # a 24K prefill on two cards behind a slow link: the floor is the link's 4577 ms; compute is 1968 ms, memory
    # 300 ms; without overlap the step needs 1968 + 4577 + 12 = 6557 ms
    f = SimpleNamespace(floor_ms=4577.0, bound="link", memory_ms=300.0, compute_ms=1968.0, link_ms=4577.0,
                        link_bytes=3.1e10, host_ms=12.0, dispatch_ms=None)
    assert floor_parts(f) == {"floor_ms": 4577.0, "bound": "link", "memory_ms": 300.0, "compute_ms": 1968.0,
                              "link_ms": 4577.0, "link_bytes": 3.1e10, "host_ms": 12.0, "dispatch_ms": None,
                              "floor_serial_ms": 6557.0}


def test_an_efficiency_cells_evidence_says_what_bounds_the_floor():
    env = Env(None, "m", Facts(), None, floor=make_floor(DENSE, MACHINE, {}, "fp16", tp=2))
    eff, evidence, why = env.efficiency("prefill", 1, 2049, 2049, 300.0)
    assert why == "" and eff == pytest.approx(evidence["floor_ms"] / 300.0)
    assert {"bound", "memory_ms", "compute_ms", "link_ms", "host_ms", "dispatch_ms", "floor_serial_ms",
            "measured_ms", "sol_workload"} <= set(evidence)
    assert evidence["floor_serial_ms"] > evidence["floor_ms"]   # the link adds to compute when nothing overlaps


def test_verify_step_is_a_multi_token_step():
    floor = make_floor(DENSE, MACHINE, {}, "fp16")
    w = Workload(phase="prefill", batch=4, context=600, compute_dtype="fp16", chunk=3)
    assert floor("prefill", 4, 600, 3)["floor_ms"] == sol(load_shape(DENSE), {}, load_ceilings(MACHINE), w).floor_ms


def test_bad_sol_inputs_are_refused_at_once(tmp_path):
    with pytest.raises(CeilingError, match="stream_gbps not in calibration"):
        make_floor(DENSE, ROOT / "tests" / "fixtures" / "machine" / "datasheet-only.json", {}, "fp16")
    with pytest.raises(CeilingError, match="matrix_tflops.int3"):
        make_floor(DENSE, MACHINE, {}, "int3")
    with pytest.raises(WorkloadError, match="unknown tensor class 'expertz'"):
        make_floor(DENSE, MACHINE, {"expertz": 4.0}, "fp16")
    unknown = tmp_path / "config.json"
    unknown.write_text('{"model_type": "not_a_family"}', encoding="utf-8")
    with pytest.raises(ShapeError, match="unsupported architecture"):
        make_floor(unknown, MACHINE, {}, "fp16")


def test_edges_native_context_before_rope_scaling():
    assert model_edges(DENSE) == [(8191, "native context 8192 before RoPE scaling -1"),
                                  (8192, "native context 8192 before RoPE scaling"),
                                  (8193, "native context 8192 before RoPE scaling +1")]


def test_edges_sliding_window_without_a_stated_native_context():
    # linear RoPE scaling with no original_max_position_embeddings: no native edge is guessed
    assert [d for d, _ in model_edges(CONFIGS / "gemma-3-27b-it.json")] == [1023, 1024, 1025]


def test_edges_sparse_attention_budget():
    # budget 2048 in blocks of 4: the KV a query reads stops growing at 2048 + 4 - 1
    assert [d for d, _ in model_edges(CONFIGS / "qwen3.8-flash-next.json")] == [2050, 2051, 2052]


def test_edges_none_for_a_plain_model():
    assert model_edges(CONFIGS / "mixtral-8x7b.json") == []


def test_native_context_inside_text_config():
    config = {"text_config": {"rope_parameters": {"original_max_position_embeddings": 4096}}}
    assert native_context(config) == 4096 and native_context({"max_position_embeddings": 4096}) is None


def projected_floor(phase, batch, context, chunk):
    return {"floor_ms": 1200.0, "bound": "compute", "link_ms": 500.0}


def test_a_projection_swaps_the_measured_links_time_for_the_stated_links():
    # 10 GB over the link: 2000 ms at 5 GB/s here, 500 ms at 20 GB/s; 3000 ms measured -> 1500 ms projected,
    # judged against the floor priced at 20 GB/s (1200 ms): 0.8
    p = Projection(projected_floor, gbps=20.0, here_gbps=5.0)
    eff, evidence, why = p.judge({"link_bytes": 1.0}, "prefill", 1, 24000, 24000, 3000.0, link_bytes=1e10)
    assert (eff, why) == (pytest.approx(0.8), "")
    assert evidence["projected"]["projected_ms"] == pytest.approx(1500.0)
    assert evidence["projected"]["link_bytes_from"] == "the server's counter"


def test_a_projection_without_the_servers_byte_count_uses_the_sol_models():
    p = Projection(projected_floor, gbps=20.0, here_gbps=5.0)
    eff, evidence, _ = p.judge({"link_bytes": 1e10}, "prefill", 1, 24000, 24000, 3000.0, link_bytes=None)
    assert eff == pytest.approx(0.8) and evidence["projected"]["link_bytes_from"] == "SOL"


def test_a_projected_step_under_the_floor_is_reported_not_judged():
    # 2200 ms measured -> 700 ms projected, under the 1200 ms floor: the all-reduce overlapped compute
    p = Projection(projected_floor, gbps=20.0, here_gbps=5.0)
    eff, evidence, why = p.judge({"link_bytes": 0.0}, "prefill", 1, 24000, 24000, 2200.0, link_bytes=1e10)
    assert eff is None and "overlaps compute" in why and evidence["projected"]["projected_ms"] == pytest.approx(700.0)


def test_an_env_with_a_projection_judges_the_projected_step_at_the_stated_links_floor():
    here = make_floor(DENSE, MACHINE, {}, "fp16", tp=2)
    there = make_floor(DENSE, MACHINE, {}, "fp16", tp=2, link_gbps=1000.0)
    env = Env(None, "m", Facts(), None, floor=here, projection=Projection(there, 1000.0, load_ceilings(MACHINE).need(
        "link_gbps").value))
    parts = here("prefill", 1, 2049, 2049)
    measured = parts["floor_serial_ms"] * 1.25
    eff, evidence, why = env.efficiency("prefill", 1, 2049, 2049, measured)
    assert why == "" and evidence["measured_ms"] == measured
    projected = evidence["projected"]
    assert projected["link_ms"] < parts["link_ms"] and projected["floor_ms"] <= parts["floor_ms"]
    assert eff == pytest.approx(projected["floor_ms"] / projected["projected_ms"])


def test_a_single_card_server_is_priced_at_its_own_card_not_the_slowest(tmp_path):
    # The top-level calibration is the slowest card's (calibrate/run.py select_calibration). A card measured at twice
    # its stream bandwidth halves a memory-bound decode floor: 30.019977216 ms -> 15.009988608 ms.
    machine = json.loads(MACHINE.read_text())
    card = {k: v for k, v in machine["calibration"].items() if not k.startswith("_")}
    card["stream_gbps"] = dict(card["stream_gbps"], value=card["stream_gbps"]["value"] * 2)
    machine["calibration_cards"] = {"cards": {"0000:aa:00.0": card}, "pairs": {}}
    path = tmp_path / "machine.json"
    path.write_text(json.dumps(machine))
    slowest = make_floor(DENSE, path, {}, "fp16")("decode", 1, 1, 1)
    own = make_floor(DENSE, path, {}, "fp16", card="0000:aa:00.0")("decode", 1, 1, 1)
    assert (slowest["bound"], own["bound"]) == ("memory", "memory")
    assert slowest["floor_ms"] == pytest.approx(30.019977216)
    assert own["floor_ms"] == pytest.approx(15.009988608)
    with pytest.raises(CeilingError, match="not found; run calibrate for this card"):
        make_floor(DENSE, path, {}, "fp16", card="0000:bb:00.0")
