"""Tests for contract/metrics_maps/ presets, no-/metrics handling, and machine calibration templates."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from gpu_lab.contract.engine import checks_correct, checks_perf, checks_soak, runner, spec
from gpu_lab.contract.engine.client import Client, RequestError
from gpu_lab.contract.engine.fake_model import Timing
from gpu_lab.contract.engine.fake_server import FakeServer
from gpu_lab.contract.engine.metrics import CANONICAL, DEFAULTS, JsonSum, MetricsReader, Series, load_map
from gpu_lab.sol.ceilings import load_ceilings

ROOT = Path(__file__).resolve().parent.parent
MAPS_DIR = ROOT / "contract" / "metrics_maps"
CONTRACT = spec.load(ROOT / "tests" / "fixtures" / "contract" / "test.yaml")
E = CONTRACT.engine
QUICK = Timing(base_ms=0.3, row_ms=0.05, prefill_token_ms=0.001)

EXPECTED_PRESETS = ("vllm.json", "radiance.json", "llamacpp.json", "minimal_http_only.json")


@pytest.mark.parametrize("filename", EXPECTED_PRESETS)
def test_every_shipped_preset_loads(filename):
    path = MAPS_DIR / filename
    assert path.is_file()
    mapping = load_map(path)
    assert set(mapping) == set(CANONICAL)


def test_preset_directory_has_no_untested_files():
    actual = sorted(p.name for p in MAPS_DIR.glob("*.json"))
    assert actual == sorted(EXPECTED_PRESETS)


def test_vllm_preset_explicitly_matches_defaults_and_spec_counters():
    mapping = load_map(MAPS_DIR / "vllm.json")
    for key, series_name in DEFAULTS.items():
        assert mapping[key] == Series(series_name)
    assert mapping["draft_tokens"] == Series("vllm:spec_decode_num_draft_tokens_total")
    assert mapping["draft_accepted"] == Series("vllm:spec_decode_num_accepted_tokens_total")
    assert mapping["decode_steps"] is None
    assert mapping["graph_steps"] is None


def test_radiance_preset_matches_radiance_metrics_map():
    preset_path = MAPS_DIR / "radiance.json"
    orig_path = ROOT / "radiance" / "metrics-map.json"
    assert json.loads(preset_path.read_text(encoding="utf-8")) == json.loads(orig_path.read_text(encoding="utf-8"))
    assert load_map(preset_path) == load_map(orig_path)


def test_llamacpp_preset_uses_llamacpp_prefix_and_nulls_absent_defaults():
    mapping = load_map(MAPS_DIR / "llamacpp.json")
    assert mapping["running"] == Series("llamacpp:requests_processing")
    assert mapping["waiting"] == Series("llamacpp:requests_deferred")
    assert mapping["kv_usage"] == Series("llamacpp:kv_cache_usage_ratio")
    assert mapping["generation_tokens"] == Series("llamacpp:tokens_predicted_total")
    for absent in ("prefix_hits", "prefix_queries", "preemptions", "decode_steps", "graph_steps"):
        assert mapping[absent] is None


def test_minimal_http_only_preset_nulls_every_canonical_metric():
    mapping = load_map(MAPS_DIR / "minimal_http_only.json")
    assert all(value is None for value in mapping.values())


def test_metrics_reader_skips_prometheus_get_when_no_series_mapped():
    class StrictClient:
        def __init__(self):
            self.json_calls: list[str] = []

        def get_text(self, path: str, timeout: float = 30) -> str:
            raise AssertionError(f"unexpected GET {path}")

        def get_json(self, path: str, timeout: float = 30) -> dict:
            self.json_calls.append(path)
            return {"passes": {"played": 5, "audited": 1}}

    client = StrictClient()
    minimal = MetricsReader(client, load_map(MAPS_DIR / "minimal_http_only.json"))
    assert minimal.read() == dict.fromkeys(CANONICAL)
    assert client.json_calls == []

    json_only_map = dict.fromkeys(CANONICAL)
    json_only_map["graph_steps"] = JsonSum("/stats", ("passes.played", "passes.audited"))
    json_reader = MetricsReader(client, json_only_map)
    values = json_reader.read()
    assert values["graph_steps"] == 6.0
    assert values["running"] is None
    assert client.json_calls == ["/stats"]


def test_json_metrics_share_one_fetch_per_route_in_each_snapshot():
    class Client:
        def __init__(self):
            self.calls = []

        def get_json(self, path, timeout):
            self.calls.append(path)
            return {"steps": len(self.calls), "recorded": 1}

    client = Client()
    reader = MetricsReader(client, {
        "graph_steps": JsonSum("/stats", ("steps",)),
        "link_bytes": JsonSum("/link", ("steps",)),
        "graph_passes": JsonSum("/stats", ("steps", "recorded")),
    })
    assert reader.read() == {"graph_steps": 1, "link_bytes": 2, "graph_passes": 2}
    assert reader.read() == {"graph_steps": 3, "link_bytes": 4, "graph_passes": 4}
    assert client.calls == ["/stats", "/link", "/stats", "/link"]


def test_fake_server_no_metrics_flag_returns_404():
    with FakeServer(metrics=False, timing=QUICK) as server:
        client = Client(server.url, timeout=10)
        with pytest.raises(RequestError) as exc:
            client.get_text("/metrics")
        assert exc.value.status == 404
        assert server.metrics_requests == 1


def test_minimal_map_against_no_metrics_server_skips_instead_of_failing():
    minimal_map = load_map(MAPS_DIR / "minimal_http_only.json")
    with FakeServer(metrics=False, max_model_len=1024, max_num_seqs=6, timing=QUICK) as server:
        env = runner.connect(server.url, "toy", CONTRACT, max_num_seqs=6, mapping=minimal_map,
                             log=lambda line: None, run_id="min")

        # cancel: running/waiting gauges unmapped -> skip, no /metrics call
        cancel_cells = checks_correct.cancel(env, E.cancel)
        assert [(c.rule, c.status) for c in cancel_cells] == [("settle", "skip")]

        # soak: settle drains and kv_growth -> skip; throughput/errors/probe -> pass
        fast_soak = dataclasses.replace(E.soak, duration_s=0.16, windows=2, concurrency=2,
                                        prompt_tokens=(16,), tokens=(4,))
        soak_cells = checks_soak.soak(env, fast_soak)
        assert [c for c in soak_cells if c.status == "fail"] == []
        by_rule = {(c.point, c.rule): c.status for c in soak_cells}
        assert by_rule[("drain=1", "settle")] == "skip"
        assert by_rule[("drain=2", "settle")] == "skip"
        assert by_rule[("last_drains", "kv_growth")] == "skip"
        assert by_rule[("run", "errors")] == "pass"
        assert by_rule[("probe", "same_output")] == "pass"

        # preemption: reads metrics without hitting /metrics; preempted -> untested (never fail)
        small_preempt = dataclasses.replace(E.preemption, requests=2, prompt_tokens=32, tokens=8)
        preempt_cells = checks_correct.preemption(env, small_preempt)
        assert [c for c in preempt_cells if c.status == "fail"] == []
        preempted = next(c for c in preempt_cells if c.rule == "preempted")
        assert preempted.status == "untested"

        # decode: step time from inter-token gaps; graph counters -> untested (never fail)
        small_decode = dataclasses.replace(E.decode, concurrency=(1,), prompt_tokens=32, tokens=10, warm_tokens=2)
        decode_cells = checks_perf.decode(env, small_decode)
        assert [c for c in decode_cells if c.status == "fail"] == []
        assert {c.status for c in decode_cells if c.rule in ("graph_replay", "graph_rerecord")} == {"untested"}

        assert server.metrics_requests == 0


def test_cache_skips_hit_when_neither_usage_nor_prefix_counter_exists():
    minimal_map = load_map(MAPS_DIR / "minimal_http_only.json")
    with FakeServer(("no_usage",), metrics=False, max_model_len=1024, max_num_seqs=6, timing=QUICK) as server:
        env = runner.connect(server.url, "toy", CONTRACT, max_num_seqs=6, mapping=minimal_map,
                             log=lambda line: None, run_id="min-cache")
        # In token-id mode, Prompts.exact still works without usage; hit reports skip rather than fail.
        cells = checks_correct.cache(env, dataclasses.replace(E.cache, prefix_tokens=64, max_hit_ttft_ratio=10.0))
        hit = next(c for c in cells if c.rule == "hit")
        assert hit.status == "skip"
        assert [c for c in cells if c.status == "fail"] == []
        assert server.metrics_requests == 0


def test_machine_example_templates_load_with_sol_ceilings():
    single_path = ROOT / "contract" / "machine.single.example.json"
    tp2_path = ROOT / "contract" / "machine.tp2.example.json"

    single = load_ceilings(single_path)
    assert "link_gbps" not in single.values
    for key in ("stream_gbps", "matrix_tflops.fp16", "matrix_tflops.bf16", "matrix_tflops.fp8",
                "matrix_tflops.iu8", "dispatch_us", "graph_dispatch_us", "host_to_device_gbps"):
        assert single.need(key).value > 0
    single_card = load_ceilings(single_path, card="0000:01:00.0")
    assert single_card.need("stream_gbps").value == single.need("stream_gbps").value

    tp2 = load_ceilings(tp2_path)
    assert tp2.need("link_gbps").value > 0
    assert load_ceilings(tp2_path, card="0000:01:00.0").need("stream_gbps").value > 0
    assert load_ceilings(tp2_path, card="0000:02:00.0").need("stream_gbps").value > 0
