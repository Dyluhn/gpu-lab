"""The plumbing under the checks: logprobs in both styles, Prometheus text through a metrics map, exact-length
prompts, and the HTTP client's errors and streams against the fake server."""
from __future__ import annotations

import json

import pytest

from gpu_lab.contract.engine.client import Client, RequestError, token_logprobs
from gpu_lab.contract.engine.fake_server import FakeServer
from gpu_lab.contract.engine.metrics import JsonSum, MetricsError, Series, _json_sum, _value, load_map, parse_prometheus
from gpu_lab.contract.engine.prompts import PromptError, Prompts


def test_token_logprobs_both_styles():
    completions = {"tokens": [" a", " b"], "token_logprobs": [-0.1, -0.2],
                   "top_logprobs": [{" a": -0.1, " z": -0.9}, {" y": -1.0, " b": -0.2}]}
    chat = {"content": [{"token": " a", "logprob": -0.1, "top_logprobs": [{"token": " z", "logprob": -0.9},
                                                                          {"token": " a", "logprob": -0.1}]}]}
    assert token_logprobs(completions) == [(" a", -0.1, [(" a", -0.1), (" z", -0.9)]),
                                           (" b", -0.2, [(" b", -0.2), (" y", -1.0)])]
    assert token_logprobs(chat) == [(" a", -0.1, [(" a", -0.1), (" z", -0.9)])]
    assert token_logprobs(None) == []


PROM = """# HELP vllm:num_requests_running Number of requests running.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 2.0
vllm:num_requests_running{engine="1",model_name="m"} 1.0
vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.25
vllm:kv_cache_usage_perc{engine="1",model_name="m"} 0.5
vllm:prefix_cache_hits_total{model_name="m, \\"quoted\\""} 4.0e3
"""


def test_prometheus_values_through_the_map():
    parsed = parse_prometheus(PROM)
    assert _value(parsed, Series("vllm:num_requests_running"), False) == 3.0
    assert _value(parsed, Series("vllm:num_requests_running", (("engine", "1"),)), False) == 1.0
    assert _value(parsed, Series("vllm:kv_cache_usage_perc"), True) == 0.5
    assert _value(parsed, Series("vllm:prefix_cache_hits_total"), False) == 4000.0
    assert _value(parsed, Series("vllm:absent"), False) is None


def test_metrics_map_overrides_and_refuses_unknown_names(tmp_path):
    path = tmp_path / "map.json"
    path.write_text(json.dumps({"_doc": "x", "decode_steps": "engine:steps_total", "prefix_hits": None,
                                "kv_usage": {"series": "kv", "labels": {"engine": "0"}}}), encoding="utf-8")
    mapping = load_map(path)
    assert mapping["decode_steps"] == Series("engine:steps_total") and mapping["prefix_hits"] is None
    assert mapping["kv_usage"] == Series("kv", (("engine", "0"),))
    assert mapping["running"] == Series("vllm:num_requests_running") and load_map()["decode_steps"] is None
    path.write_text(json.dumps({"decode_stepz": "x"}), encoding="utf-8")
    with pytest.raises(MetricsError, match="unknown metric 'decode_stepz'"):
        load_map(path)
    path.write_text(json.dumps({"running": 3}), encoding="utf-8")
    with pytest.raises(MetricsError, match="'running' must be a series name"):
        load_map(path)


def test_exact_prompts_keep_their_prefix_and_refuse_impossible_lengths():
    text = Prompts("text", head_tokens=30, overhead=1)
    long, longer = text.exact(100, "n").split(), text.exact(101, "n").split()
    assert len(long) == 99 and longer[:99] == long                     # cut at the end, prefix kept
    assert text.exact(100, "n").split()[:9] != text.exact(100, "m").split()[:9]   # the nonce leads
    with pytest.raises(PromptError, match="server adds 1 token"):
        text.exact(1, "n")
    ids = Prompts("ids", head_tokens=30, id_span=50)
    assert len(ids.exact(1, "n")) == 1 and ids.exact(40, "n")[:20] == ids.exact(60, "n")[:20]
    assert all(1000 <= i < 1050 for i in ids.exact(60, "n"))
    with pytest.raises(PromptError, match="cannot be checked"):
        Prompts("none", 30, why="no usage, so a length cannot be checked").exact(10, "n")


def test_distinct_prompts_differ_in_their_first_line():
    p = Prompts("ids", head_tokens=30)
    first = [p.distinct(i, 3, 64).split(".")[0] for i in range(3)]
    assert first == ["Request 1 of 3", "Request 2 of 3", "Request 3 of 3"]
    assert len(p.distinct(0, 3, 64).split()) == len(p.distinct(0, 3, 30).split()) + 34


@pytest.fixture
def fake():
    with FakeServer(max_model_len=256) as server:
        yield server


def test_client_errors_carry_status_body_and_request(fake):
    client = Client(fake.url + "/v1", timeout=10)    # a trailing /v1 is the same server
    with pytest.raises(RequestError) as e:
        client.post_json("/v1/completions", {"model": "toy", "prompt": "a b", "max_tokens": 999})
    assert e.value.status == 400 and "maximum context length is 256" in e.value.body
    assert "POST " in e.value.request and '"max_tokens": 999' in e.value.request
    with pytest.raises(RequestError, match="HTTP 404"):
        client.get_text("/nope")


def test_stream_records_chunks_usage_and_closes_early(fake):
    client = Client(fake.url, timeout=10)
    body = {"model": "toy", "prompt": "a b c", "max_tokens": 12, "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True}, "logprobs": 1}
    s = client.stream("/v1/completions", body)
    assert len(s.chunks) == 12 and s.usage["completion_tokens"] == 12 and s.finish_reason == "length"
    assert len(s.logprobs) == 12 and s.ttft is not None and s.ttft > 0
    assert [c.t for c in s.chunks] == sorted(c.t for c in s.chunks)
    early = client.stream("/v1/completions", {**body, "max_tokens": 200}, close_after=3)
    assert early.closed_early and len(early.chunks) == 3


def test_metrics_map_reads_a_json_page_entry_and_refuses_a_malformed_one(tmp_path):
    path = tmp_path / "map.json"
    path.write_text(json.dumps({"graph_steps": {"json": "/stats", "sum": ["passes.played", "passes.audited"]}}))
    assert load_map(path)["graph_steps"] == JsonSum("/stats", ("passes.played", "passes.audited"))
    for bad in ({"json": "stats", "sum": ["a"]}, {"json": "/stats", "sum": []}, {"json": "/stats"}):
        path.write_text(json.dumps({"graph_steps": bad}))
        with pytest.raises(MetricsError, match="graph_steps"):
            load_map(path)


def test_json_sum_adds_dotted_fields_and_is_none_when_one_is_missing():
    page = {"passes": {"played": 10, "audited": 1, "flag": True}}
    assert _json_sum(page, JsonSum("/stats", ("passes.played", "passes.audited"))) == 11
    assert _json_sum(page, JsonSum("/stats", ("passes.played", "passes.recorded"))) is None
    assert _json_sum(page, JsonSum("/stats", ("passes.flag",))) is None
