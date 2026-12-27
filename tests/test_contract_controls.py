"""Controls for the serving contract's engine layer (contract/README.md, "Controls").

Every check runs twice: against the clean fake server, where every cell must pass, and against the fault switch
made for it, where the named cell and rule must fail and nothing else may. The stub SOL floor is 0.9 x the fake's
own step time, so the clean fake measures near efficiency 0.85 and a step made twice as slow near 0.45; the bars in
tests/fixtures/contract/test.yaml sit between. Checks that judge TTFT run on a fake with 5 ms steps, so the HTTP
round trip stays a small share of a one-step prefill; checks that judge no time run on a fast one.
"""
from __future__ import annotations

import dataclasses
import threading
from pathlib import Path

import pytest

from gpu_lab.contract.engine import checks_correct, checks_features, checks_perf, checks_soak, runner, spec
from gpu_lab.contract.engine.fake_model import Timing
from gpu_lab.contract.engine.fake_server import FakeServer
from gpu_lab.contract.engine.floors import NO_SOL, model_edges
from gpu_lab.contract.engine.metrics import load_map
from gpu_lab.contract.engine.prompts import Prompts

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "contract"
CONTRACT = spec.load(FIXTURES / "test.yaml")
E = CONTRACT.engine
EDGES = model_edges(FIXTURES / "tiny-config.json")
MAX_LEN, MAX_SEQS = 1024, 6
QUICK = Timing(base_ms=0.3, row_ms=0.05, prefill_token_ms=0.001)   # for checks that do not judge time
SLOW = Timing(base_ms=5.0)   # for TTFT: a one-step prefill must dwarf the HTTP round trip


def stub_floor(t: Timing):
    """0.9 x what the fake takes: a decode step of `batch` rows, a lone cold prefill, or a spec verify step."""
    def floor(phase: str, batch: int, context: int, chunk: int) -> dict:
        if phase == "decode":
            return {"floor_ms": 0.9 * t.decode_ms(batch)}
        if chunk == context:
            return {"floor_ms": 0.9 * t.prefill_ms(context)}
        return {"floor_ms": 0.9 * t.decode_ms(batch * chunk)}
    return floor


@pytest.fixture
def fake():
    servers = []

    def start(*faults, spec_depth=0, cache_blocks=4096, metrics_map=None, sol=True, edges=EDGES, timing=Timing(),
              seqs=MAX_SEQS, kv_blocks=8192, **facts):
        server = FakeServer(faults, max_model_len=MAX_LEN, max_num_seqs=seqs, spec_depth=spec_depth,
                            cache_blocks=cache_blocks, timing=timing, kv_blocks=kv_blocks)
        servers.append(server)
        server.start()
        return runner.connect(server.url, "toy", CONTRACT, max_num_seqs=facts.get("max_num_seqs", seqs),
                              spec_depth=spec_depth, floor=stub_floor(server.timing) if sol else None, edges=edges,
                              mapping=load_map(metrics_map), log=lambda line: None, run_id="test")

    yield start
    for server in servers:
        server.stop()


def failed(cells) -> set:
    return {(c.point, c.rule) for c in cells if c.status == "fail"}


def assert_all_pass(cells) -> None:
    assert cells, "a check returned no cells"
    bad = [c.line() for c in cells if c.status != "pass"]
    assert bad == []


# --- decode: efficiency, cliff, throughput, p99/p50 ---

@pytest.mark.slow
def test_decode_clean_passes(fake):
    # 10 ms fake steps: at the default 2 ms, host jitter under load (the full suite beside a GPU run) failed a
    # clean run's efficiency or cliff about 1 time in 4.
    cells = checks_perf.decode(fake(timing=Timing(base_ms=10.0)), E.decode)
    assert_all_pass([c for c in cells if c.rule not in ("graph_replay", "graph_rerecord")])
    assert {c.point for c in cells} == {"C=1", "C=2", "C=4", "C=max", "*"}
    assert next(c for c in cells if c.point == "C=max").evidence["c"] == MAX_SEQS


@pytest.mark.slow
def test_graph_replay_without_a_counter_is_one_untested_cell(fake):
    for env, names in ((fake(), "graph_steps and decode_steps"),
                       (fake("no_graph_counter", metrics_map=FIXTURES / "fake-metrics.json"), "graph_steps")):
        graph = [c for c in checks_perf.decode(env, E.decode) if c.rule == "graph_replay"]
        assert [(c.point, c.status) for c in graph] == [("*", "untested")]
        assert f"metrics map key {names} names no series" in graph[0].reason


@pytest.mark.slow
def test_graph_replay_falling_back_to_eager_at_one_concurrency_fails_that_point(fake):
    env = fake("graph_fallback_at=4", metrics_map=FIXTURES / "fake-metrics.json", sol=False)
    graph = [c for c in checks_perf.decode(env, E.decode) if c.rule == "graph_replay"]   # counters, not timing
    assert {c.point: c.status for c in graph} == {"C=1": "pass", "C=2": "pass", "C=4": "fail", "C=max": "pass"}
    assert "ran eagerly, not on a recorded graph" in next(c for c in graph if c.status == "fail").reason


STATS_MAP = FIXTURES / "fake-stats-metrics.json"   # graph counters from /stats passes, as radiance's map reads them


def graph_rules(cells) -> dict:
    return {(c.point, c.rule): c.status for c in cells if c.rule in ("graph_replay", "graph_rerecord")}


@pytest.mark.slow
def test_graph_counters_read_from_a_json_page_pass_a_clean_server(fake):
    cells = checks_perf.decode(fake(metrics_map=STATS_MAP, sol=False), E.decode)
    points = ("C=1", "C=2", "C=4", "C=max")
    assert graph_rules(cells) == {(p, r): "pass" for p in points for r in ("graph_replay", "graph_rerecord")}
    assert {c.value for c in cells if c.rule == "graph_replay"} == {1.0}


@pytest.mark.slow
def test_graph_eager_fallback_read_from_a_json_page_fails_that_point(fake):
    cells = checks_perf.decode(fake("graph_fallback_at=4", metrics_map=STATS_MAP, sol=False), E.decode)
    assert {k for k, v in graph_rules(cells).items() if v == "fail"} == {("C=4", "graph_replay")}


@pytest.mark.slow
def test_decode_counters_are_read_while_all_streams_are_running(fake, monkeypatch):
    # Admit one prompt per step. C=6 passes through C=4 as the streams drain.
    env = fake("graph_fallback_at=4", metrics_map=STATS_MAP, sol=False, timing=Timing(prefill_budget=64))
    read, running = env.metrics.read, []

    def sample():
        values = read()
        running.append(values["running"])
        return values

    monkeypatch.setattr(env.metrics, "read", sample)
    cells = checks_perf.decode(env, dataclasses.replace(E.decode, concurrency=(4, "max")))
    assert running == [4, 4, 6, 6]
    for cell in cells:
        if cell.rule == "efficiency":
            assert 0 < cell.evidence["counter_window_s"] <= cell.evidence["window_s"]
    assert {c.point: c.status for c in cells if c.rule == "graph_replay"} == {"C=4": "fail", "C=max": "pass"}


@pytest.mark.slow
def test_decode_discards_a_counter_read_that_finished_outside_the_window(fake, monkeypatch):
    env = fake("graph_fallback_at=2", metrics_map=STATS_MAP, sol=False)
    stream, read = env.stream, env.metrics.read
    finished = threading.Event()
    first = True

    def end_stream(*args, **kwargs):
        result = stream(*args, **kwargs)
        finished.set()
        return result

    def late_snapshot():
        nonlocal first
        if not first:
            assert finished.wait(5)
        first = False
        return read()

    monkeypatch.setattr(env, "stream", end_stream)
    monkeypatch.setattr(env.metrics, "read", late_snapshot)
    cells = checks_perf.decode(env, dataclasses.replace(E.decode, concurrency=(2,)))
    graph = [c for c in cells if c.rule == "graph_replay"]
    assert [(c.point, c.status) for c in graph] == [("C=2", "skip")]
    assert "outside" in graph[0].reason
    evidence = next(c.evidence for c in cells if c.rule == "efficiency")
    assert evidence["step_from"] == "median inter-token gap"
    assert evidence["decode_steps_counted"] is None and evidence["link_bytes_counted"] is None


@pytest.mark.slow
def test_graph_recorded_every_step_fails_rerecord_not_replay(fake):
    cells = checks_perf.decode(fake("graph_rerecord", metrics_map=STATS_MAP, sol=False), E.decode)
    assert {k for k, v in graph_rules(cells).items() if v == "fail"} == {
        (p, "graph_rerecord") for p in ("C=1", "C=2", "C=4", "C=max")}


@pytest.mark.slow
def test_graph_without_a_recording_counter_leaves_rerecord_one_untested_cell(fake):
    env = fake(metrics_map=FIXTURES / "fake-metrics.json", sol=False)
    env.metrics.mapping = {**env.metrics.mapping, "graph_recorded": None}
    rerecord = [c for c in checks_perf.decode(env, E.decode) if c.rule == "graph_rerecord"]
    assert [(c.point, c.status) for c in rerecord] == [("*", "untested")]


@pytest.mark.slow
def test_decode_slow_step_at_one_concurrency_fails_that_point(fake):
    cells = checks_perf.decode(fake("slow_at=4"), E.decode)
    assert failed(cells) == {("C=4", "efficiency"), ("C=4", "cliff"), ("C=4", "throughput")}


@pytest.mark.slow
def test_decode_stall_fails_p99_everywhere(fake):
    cells = checks_perf.decode(fake("stall"), E.decode)
    assert failed(cells) == {(p, "p99_over_p50") for p in ("C=1", "C=2", "C=4", "C=max")}


@pytest.mark.slow
def test_decode_step_from_the_engine_counter(fake):
    cells = checks_perf.decode(fake(metrics_map=FIXTURES / "fake-metrics.json"), E.decode)
    assert_all_pass(cells)
    assert {c.evidence["step_from"] for c in cells if c.rule == "efficiency"} == {"decode-step counter"}
    assert {c.point: c.value for c in cells if c.rule == "graph_replay"} == dict.fromkeys(
        ("C=1", "C=2", "C=4", "C=max"), 1.0)


@pytest.mark.slow
def test_decode_without_sol_inputs_skips_efficiency_and_cliff(fake):
    # Match the clean timing control. With 2 ms steps a short host scheduling
    # delay alone can cross the tail-ratio limit on an otherwise healthy server.
    cells = checks_perf.decode(fake(sol=False, timing=Timing(base_ms=10.0)), E.decode)
    tails = [c for c in cells if c.rule == "p99_over_p50"]
    assert {c.point for c in tails} == {"C=1", "C=2", "C=4", "C=max"}
    assert_all_pass(tails)
    skipped = {(c.point, c.rule) for c in cells if c.status == "skip"}
    assert {rule for _, rule in skipped} == {"efficiency", "cliff"}
    assert all(c.reason == NO_SOL for c in cells if c.rule == "efficiency")
    assert failed(cells) == set()


@pytest.mark.slow
def test_decode_above_max_num_seqs_is_skipped(fake):
    cells = checks_perf.decode(fake(max_num_seqs=3), E.decode)
    c4 = next(c for c in cells if c.point == "C=4" and c.rule == "efficiency")
    assert c4.status == "skip" and "above the server's max-num-seqs 3" in c4.reason
    assert next(c for c in cells if c.point == "C=max" and c.rule == "efficiency").evidence["c"] == 3
    assert failed(cells) == set()


# --- spec: the verify step ---

@pytest.mark.slow
def test_spec_clean_passes_and_off_is_skipped(fake):
    assert_all_pass(checks_perf.spec(fake(spec_depth=2), E.spec, E.decode))
    off = checks_perf.spec(fake(), E.spec, E.decode)
    assert {c.status for c in off} == {"skip"}


@pytest.mark.slow
def test_spec_reports_draft_acceptance_from_the_counters(fake):
    cells = checks_perf.spec(fake(spec_depth=2, metrics_map=FIXTURES / "fake-metrics.json"), E.spec, E.decode)
    assert_all_pass(cells)
    assert {c.evidence["draft_acceptance"] for c in cells if c.rule == "efficiency"} == {1.0}
    assert {c.evidence["step_from"] for c in cells if c.rule == "efficiency"} == {"decode-step counter"}


@pytest.mark.slow
def test_spec_slow_verify_step_fails_that_point_its_cliff_and_throughput(fake):
    cells = checks_perf.spec(fake("slow_at=2", spec_depth=2), E.spec, E.decode)
    assert failed(cells) == {("C=2", "efficiency"), ("C=2", "cliff"), ("C=2", "throughput")}


STAGGERED = Timing(chunk=16, prefill_budget=16)   # request i of C starts decoding 4 steps after request i-1


@pytest.mark.slow
def test_spec_on_windows_cover_the_same_steps_as_spec_off(fake):
    # depth 2 drafts 3 tokens a step: with an unscaled budget request 0 finishes before request 5 is warm
    env = fake(spec_depth=2, timing=STAGGERED)
    cells = checks_perf.decode(env, E.decode) + checks_perf.spec(env, dataclasses.replace(E.spec, concurrency=(1, 6)),
                                                                 E.decode)
    assert [c.line() for c in cells if "no window" in c.reason] == []
    assert failed(cells) == set()
    assert next(c for c in cells if (c.check, c.point, c.rule) == ("decode", "C=max", "p99_over_p50")).status == "pass"
    assert next(c for c in cells if (c.check, c.point) == ("spec", "C=6")).status == "pass"


@pytest.mark.slow
def test_decode_is_not_judged_against_the_plain_floor_with_spec_on(fake):
    cells = checks_perf.decode(fake(spec_depth=2), E.decode)
    assert {c.status for c in cells if c.rule in ("efficiency", "cliff")} == {"skip"}
    assert failed(cells) == set()


# --- context: depths and model edges ---

@pytest.mark.slow
def test_context_clean_passes_with_model_edges(fake):
    cells = checks_perf.context(fake(), E.context)
    assert_all_pass(cells)
    depths = [c.point for c in cells if c.rule == "efficiency"]
    assert depths == ["depth=1", "depth=200", "depth=255", "depth=256", "depth=257", "depth=511", "depth=512",
                      "depth=513", "depth=max"]


@pytest.mark.slow
def test_context_slow_long_prompts_fail_from_that_depth(fake):
    cells = checks_perf.context(fake("slow_from_depth=512"), E.context)
    assert failed(cells) == {("depth=512", "efficiency"), ("depth=513", "efficiency"),
                             ("depth=max", "efficiency"), ("depth=512", "cliff")}


@pytest.mark.slow
def test_context_without_config_skips_the_edges(fake):
    cells = checks_perf.context(fake(edges=None), E.context)
    edge = next(c for c in cells if c.point == "model_edges")
    assert edge.status == "skip" and "--config" in edge.reason


@pytest.mark.slow
def test_context_in_text_mode(fake):
    env = fake("no_token_ids")
    assert env.prompts.mode == "text" and env.prompts.overhead == 0
    assert_all_pass(checks_perf.context(env, E.context))


def test_exact_lengths_without_usage_are_skipped_not_passed(fake):
    env = fake("no_token_ids", "no_usage")
    assert env.prompts.mode == "none"
    cells = checks_perf.prefill(env, dataclasses.replace(E.prefill, beside_decode=None))
    assert {c.status for c in cells} == {"skip"}


# --- prefill and beside_decode ---

@pytest.mark.slow
def test_prefill_clean_passes(fake):
    assert_all_pass(checks_perf.prefill(fake(timing=SLOW), E.prefill))


@pytest.mark.slow
def test_prefill_in_text_mode(fake):
    env = fake("no_token_ids", timing=SLOW)
    assert env.prompts.mode == "text"
    assert_all_pass(checks_perf.prefill(env, E.prefill))


def test_prefill_slow_at_one_length_fails_that_length(fake):
    cells = checks_perf.prefill(fake("prefill_slow_at=65", timing=SLOW),
                                dataclasses.replace(E.prefill, beside_decode=None))
    assert failed(cells) == {("length=65", "efficiency"), ("length=65", "cliff")}


def test_decoders_stalled_by_a_prefill_fail_beside_decode(fake):
    cell = checks_perf.beside_decode(fake("itl_beside_prefill"), E.prefill.beside_decode)
    assert (cell.point, cell.rule, cell.status) == ("beside_decode", "itl_ratio", "fail")
    assert cell.value > E.prefill.beside_decode.max_itl_ratio


# --- cache ---

@pytest.mark.slow
def test_cache_clean_passes(fake):
    assert_all_pass(checks_correct.cache(fake(timing=SLOW), E.cache))


@pytest.mark.slow
def test_cache_off_fails_hit_and_ttft(fake):
    assert failed(checks_correct.cache(fake("cache_off", timing=SLOW), E.cache)) == {("prefix=256", "hit"),
                                                                                     ("prefix=256", "ttft_ratio")}


@pytest.mark.slow
def test_wrong_output_on_a_hit_fails_same_output(fake):
    assert failed(checks_correct.cache(fake("cache_wrong", timing=SLOW), E.cache)) == {("prefix=256", "same_output")}


@pytest.mark.slow
def test_cache_eviction_round(fake):
    evict = dataclasses.replace(E.cache, evict_prefixes=3)   # 3 x 16 blocks push the first prefix out of 40
    assert_all_pass(checks_correct.cache(fake(cache_blocks=40, timing=SLOW), evict))
    cells = checks_correct.cache(fake("evict_wrong", cache_blocks=40, timing=SLOW), evict)
    assert failed(cells) == {("prefix=256", "evict_same_output")}


@pytest.mark.slow
def test_cache_in_text_mode(fake):
    assert_all_pass(checks_correct.cache(fake("no_token_ids", timing=SLOW), E.cache))


# --- invariance ---

@pytest.mark.slow
def test_invariance_clean_passes(fake):
    assert_all_pass(checks_correct.invariance(fake(), E.invariance))


@pytest.mark.slow
def test_batch_dependent_output_fails_invariance(fake):
    cells = checks_correct.invariance(fake("batch_variant"), E.invariance)
    assert failed(cells) == {("batch=2", "tokens"), ("batch=4", "tokens")}
    assert "0.600 (alone) and 0.600 (batch)" in next(c for c in cells if c.rule == "tokens").reason


@pytest.mark.slow
def test_invariance_compares_every_request_not_only_the_first(fake):
    # the batch's first request decodes as it does alone; the others do not
    cells = checks_correct.invariance(fake("batch_variant_not_first"), E.invariance)
    assert {"tokens"} <= {c.rule for c in cells if c.status == "fail"}
    tokens = [c for c in cells if c.rule == "tokens" and c.status == "fail"]
    assert all(1 not in c.evidence["failed"] and c.reason.startswith("request ") for c in tokens)


@pytest.mark.slow
def test_output_that_changes_only_at_a_large_batch_fails_only_there(fake):
    sizes = dataclasses.replace(E.invariance, batch=(8, 16, "max"))
    assert_all_pass(checks_correct.invariance(fake(seqs=16), sizes))
    cells = checks_correct.invariance(fake("batch_variant_from=16", seqs=16), sizes)
    assert {("batch=16", "tokens"), ("batch=max", "tokens")} <= failed(cells)   # a changed logprob may fail too
    assert {point for point, _ in failed(cells)} == {"batch=16", "batch=max"}


@pytest.mark.slow
def test_output_that_changes_only_past_a_context_length_fails_only_at_the_long_prompt(fake):
    lengths = dataclasses.replace(E.invariance, prompt_tokens=(64, 300))
    clean = checks_correct.invariance(fake(), lengths)
    assert_all_pass(clean)
    assert {c.point for c in clean} == {"batch=2,prompt=64", "batch=4,prompt=64", "batch=2,prompt=300",
                                        "batch=4,prompt=300"}
    cells = checks_correct.invariance(fake("batch_variant_past=200"), lengths)
    assert {point for point, _ in failed(cells)} == {"batch=2,prompt=300", "batch=4,prompt=300"}
    assert {("batch=2,prompt=300", "tokens"), ("batch=4,prompt=300", "tokens")} <= failed(cells)


def test_invariance_above_max_num_seqs_is_skipped(fake):
    cells = checks_correct.invariance(fake(max_num_seqs=3), E.invariance)
    assert {(c.point, c.status) for c in cells} == {("batch=2", "pass"), ("batch=4", "skip")}


@pytest.mark.slow
def test_invariance_without_logprobs_is_exact_equality_and_skips_the_delta(fake):
    cells = {c.rule: c.status for c in checks_correct.invariance(fake("no_logprobs"), E.invariance)}
    assert cells == {"tokens": "pass", "logprob_delta": "skip"}


def test_divergence_at_a_tie_passes_and_elsewhere_fails():
    def entry(token, lp, gap):
        return (token, lp, [(token, lp), ("other", lp - gap)])
    solo = [entry("a", -0.1, 0.9), entry("b", -0.5, 0.05)]
    tie = [entry("a", -0.11, 0.9), entry("c", -0.5, 0.04)]
    cells = {c.rule: c.status for c in checks_correct._judge_invariance("batch=2", E.invariance, solo, tie)}
    assert cells == {"tokens": "pass", "logprob_delta": "pass"}
    far = [entry("a", -0.3, 0.9), entry("c", -0.5, 0.6)]
    cells = {c.rule: c.status for c in checks_correct._judge_invariance("batch=2", E.invariance, solo, far)}
    assert cells == {"tokens": "fail", "logprob_delta": "fail"}


# --- preemption ---

SMALL_KV = 30   # blocks: the 4 test requests fit at admission (4 x 7) and outgrow it while decoding (4 x 9)
MAPPED = FIXTURES / "fake-metrics.json"   # names the fake's KV capacity, so preemption sizes its prompts


def preemption_cells(env, **change):
    return checks_correct.preemption(env, dataclasses.replace(E.preemption, **change))


@pytest.mark.slow
def test_preemption_clean_passes_on_a_server_short_of_kv(fake):
    cells = preemption_cells(fake(kv_blocks=SMALL_KV))
    assert_all_pass(cells)
    assert {c.point for c in cells} == {"request=1", "request=2", "request=3", "request=4", "requests=4"}
    preempted = next(c for c in cells if c.rule == "preempted")
    assert preempted.value >= 1 and preempted.evidence["sized_from"] == "the contract"


@pytest.mark.slow
def test_preemption_sizes_its_prompts_from_the_kv_capacity(fake):
    # 16-token prompts never fill 480 tokens of KV; sized from it: (480 - 4 x 40 / 2) / 4 = 100 tokens each
    cells = preemption_cells(fake(kv_blocks=SMALL_KV, metrics_map=MAPPED), prompt_tokens=16)
    assert_all_pass(cells)
    evidence = next(c for c in cells if c.rule == "preempted").evidence
    assert (evidence["kv_capacity_tokens"], evidence["prompt_tokens"], evidence["sized_from"]) == (
        480, 100, "kv_capacity_tokens")


def test_a_server_holding_more_than_max_kv_tokens_is_untested(fake):
    cells = preemption_cells(fake(metrics_map=MAPPED))   # 8192 blocks: 131072 tokens > 4096
    assert {c.status for c in cells} == {"untested"}
    assert "holds 131072 tokens of KV, more than max_kv_tokens 4096" in cells[0].reason
    assert "small-KV variant" in cells[0].reason


@pytest.mark.slow
def test_wrong_output_after_a_recompute_fails_that_request(fake):
    cells = preemption_cells(fake("preempt_wrong", kv_blocks=SMALL_KV))
    wrong = {point for point, rule in failed(cells) if rule == "tokens"}
    assert 1 <= len(wrong) <= 3   # the newest running requests are preempted; the oldest never is
    assert next(c for c in cells if c.rule == "preempted").status == "pass"
    assert "(concurrent)" in next(c for c in cells if c.status == "fail" and c.rule == "tokens").reason


@pytest.mark.slow
def test_an_engine_that_never_preempts_is_untested_not_passed(fake):
    cells = preemption_cells(fake("no_preempt", kv_blocks=SMALL_KV))
    cell = next(c for c in cells if c.rule == "preempted")
    assert (cell.status, cell.value) == ("untested", 0)
    assert "KV holds between 400 and 560 tokens" in cell.reason
    assert failed(cells) == set()


@pytest.mark.slow
def test_preemption_judges_by_its_own_bars(fake):
    cells = preemption_cells(fake("preempt_wrong", kv_blocks=SMALL_KV), tie_nats=1.0, max_logprob_delta=10.0)
    assert failed(cells) == set()   # the fake's 0.6-nat top-two gap is a tie under these bars


# --- determinism ---

def test_determinism_clean_passes(fake):
    assert_all_pass(checks_correct.determinism(fake(timing=QUICK), E.determinism))


def test_nondeterministic_greedy_fails(fake):
    cells = checks_correct.determinism(fake("nondeterministic", timing=QUICK), E.determinism)
    assert ("repeats=2", "greedy_identical") in failed(cells)


def test_ignored_seed_fails_only_the_seeded_repeat(fake):
    cells = checks_correct.determinism(fake("seed_ignored", timing=QUICK), E.determinism)
    assert failed(cells) == {("seed", "seeded_identical")}


# --- cancel ---

def test_cancel_clean_passes(fake):
    assert_all_pass(checks_correct.cancel(fake(), E.cancel))


@pytest.mark.slow
def test_requests_left_running_after_cancel_fail_settle(fake):
    cells = checks_correct.cancel(fake("leak_on_cancel"), E.cancel)
    assert {("round=1", "settle"), ("round=2", "settle")} <= failed(cells)
    assert next(c for c in cells if c.rule == "alive").status == "pass"


def test_kv_growing_per_round_fails_kv_growth(fake):
    assert failed(checks_correct.cancel(fake("kv_leak"), E.cancel)) == {("rounds=2", "kv_growth")}


# --- soak: seconds of closed-loop load (test.yaml), three windows, a drain after the first, the middle and the last ---

@pytest.mark.slow
def test_soak_clean_passes(fake):
    cells = checks_soak.soak(fake(), E.soak)
    assert_all_pass(cells)
    assert {(c.point, c.rule) for c in cells} == {
        ("run", "errors"), ("first/last", "throughput"), ("first/last", "itl_p50"), ("drain=1", "settle"),
        ("drain=2", "settle"), ("drain=3", "settle"), ("last_drains", "kv_growth"), ("probe", "same_output")}
    probe = next(c for c in cells if c.rule == "same_output").evidence["before"]
    assert len(set(probe.split())) > 8   # the prose probe's greedy text is not one token repeated


@pytest.mark.slow
def test_soak_kv_growing_per_request_fails_kv_growth(fake):
    cells = checks_soak.soak(fake("kv_leak_done", kv_blocks=1024), E.soak)
    assert failed(cells) == {("last_drains", "kv_growth")}
    usage = next(c for c in cells if c.rule == "kv_growth").evidence["kv_usage_after_drains"]
    assert list(usage) == ["drain=1", "drain=2", "drain=3"] and usage["drain=1"] < usage["drain=2"] < usage["drain=3"]


@pytest.mark.slow
def test_soak_kv_that_fills_like_a_prefix_cache_and_plateaus_passes(fake):
    cells = checks_soak.soak(fake("kv_cache_fill", kv_blocks=1024), E.soak)
    assert_all_pass(cells)
    usage = next(c for c in cells if c.rule == "kv_growth").evidence["kv_usage_after_drains"]
    assert usage["drain=1"] > 0 and usage["drain=2"] == usage["drain=3"]   # it filled early, then held


def test_soak_windows_replay_one_request_sequence():
    class Env:
        prompts = Prompts("ids", 0)

        def nonce(self, tag):
            return tag

    load = checks_soak.Load(Env(), E.soak)   # shapes: prompt_tokens [16, 64] x tokens [8, 24], round-robin
    first = [(len(p), t) for p, t in (load.prompt(j, k) for j, k in enumerate(range(8)))]
    later = [(len(p), t) for p, t in (load.prompt(100 + j, k) for j, k in enumerate(range(8)))]
    assert first == later == [(16, 8), (16, 24), (64, 8), (64, 24)] * 2
    assert len({tuple(load.prompt(j, 1)[0]) for j in range(4)}) == 4   # distinct prompts at one place in the sequence


@pytest.mark.slow
def test_soak_steps_slowing_with_time_fail_throughput_and_latency(fake):
    assert failed(checks_soak.soak(fake("slowdown"), E.soak)) == {("first/last", "throughput"),
                                                                   ("first/last", "itl_p50")}


@pytest.mark.slow
def test_soak_every_seventh_request_failing_fails_errors(fake):
    cells = checks_soak.soak(fake("error_every=7"), E.soak)
    assert failed(cells) == {("run", "errors")}
    assert "HTTP 500" in next(c for c in cells if c.rule == "errors").reason


@pytest.mark.slow
def test_soak_request_stuck_after_it_ended_fails_every_drain(fake):
    cells = checks_soak.soak(fake("stuck_request"), E.soak)
    assert failed(cells) == {("drain=1", "settle"), ("drain=2", "settle"), ("drain=3", "settle")}
    assert "requests stuck" in next(c for c in cells if c.status == "fail").reason
    assert next(c for c in cells if c.rule == "kv_growth").status == "skip"


@pytest.mark.slow
def test_soak_greedy_drifting_over_the_run_fails_the_probe(fake):
    cells = checks_soak.soak(fake("nondeterministic"), E.soak)
    assert ("probe", "same_output") in failed(cells)


# --- features ---

def test_features_clean_pass(fake):
    assert_all_pass(checks_features.features(fake(timing=QUICK), E.features))


@pytest.mark.parametrize("fault, broken", [
    ("ignore_stop", {"stop"}),
    ("ignore_max_tokens", {"max_tokens"}),
    ("n_one", {"n"}),
    ("no_logprobs", {"logprobs", "chat_logprobs"}),
    ("bad_utf8", {"utf8"}),
    ("no_usage", {"stream_usage"}),
    ("chat_404", {"chat", "chat_logprobs", "json_schema", "tools"}),
    ("seed_ignored", {"seed"}),
    ("no_json_schema", {"json_schema"}),
    ("no_tools", {"tools"}),
    ("stream_drop", {"stream", "utf8"}),
    ("empty_text", {"completions", "seed", "stream", "utf8"}),
])
@pytest.mark.slow
def test_each_feature_fault_fails_its_feature(fake, fault, broken):
    cells = checks_features.features(fake(fault, timing=QUICK), E.features)
    assert {c.point for c in cells if c.status == "fail"} == broken


def test_unjudgeable_features_skip_rather_than_pass(fake):
    cells = {c.point: c for c in checks_features.features(fake("no_usage", timing=QUICK), ("max_tokens",))}
    assert cells["max_tokens"].status == "skip" and "usage" in cells["max_tokens"].reason


def test_length_forcing_falls_back_when_ignore_eos_is_refused(fake):
    env = fake("no_ignore_eos", timing=QUICK)
    assert env.facts.ignore_eos is False and "ignore_eos" not in env.body("x", 1)
    assert_all_pass(checks_features.features(env, ("completions", "max_tokens", "stream")))
