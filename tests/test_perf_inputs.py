"""Live adapters, numerical modeling, and in-process callbacks with custom dimensions."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gpu_lab.engines.runner import peak_overlap
from gpu_lab.perf import compare, measure
from gpu_lab.perf.suite import load
from gpu_lab.workflow.cli import initialize


def new_project(path, *, source="paired", jobs=None):
    path.mkdir(exist_ok=True)
    (path / "performance.toml").write_text(
        f"""
schema = 1
source = "{source}"
name = "Two render sizes"
identity = {{ gpu = "fixture", plugin = "arbitrary-1" }}
baseline = "v1"
pairs = 2
min_gain_pct = 5
max_regression_pct = 2
goal = "both"
[goals]
both = ["tiny","wide"]
[directions]
"""
        + (
            jobs
            or """
frames = "higher"
noise = "lower"
[workloads.tiny]
metric = "frames"
guards = ["noise"]
conditions = { pixels = 64 }
max_error = 0.001
oracle = "independent-renderer"
[workloads.wide]
metric = "frames"
guards = ["noise"]
conditions = { pixels = 4096 }
max_error = 0.001
oracle = "independent-renderer"
"""
        )
    )


def renderer(request):
    return {
        "conditions": request["conditions"],
        "oracle": "independent-renderer",
        "error": 0.001,
        "metrics": {
            "frames": 105 if request["arm"] == "candidate" else 100,
            "noise": 102 if request["arm"] == "candidate" else 100,
        },
    }


def test_measure_loaded_models_per_call_data_and_exact_boundaries(tmp_path):
    new_project(tmp_path)
    calls = []

    def checked(request):
        calls.append((request["workload"], request["arm"], request["pair"]))
        return renderer(request)

    result = measure(tmp_path, checked, checked, build="fast")
    assert result["promoted"]
    assert [r["worst_pct"] for r in result["rows"]] == [5, -2, 5, -2]
    assert calls == [
        (size, arm, pair)
        for size in ["tiny", "wide"]
        for arm, pair in (("baseline", 1), ("candidate", 1), ("candidate", 2), ("baseline", 2))
    ]

    def fail(request):
        raise RuntimeError("private customer input")

    result = measure(tmp_path, renderer, fail, build="broken")
    assert result["verdict"] == "error" and result["untested"] == ["tiny", "wide"]
    assert "private customer input" not in json.dumps(result)


def test_callback_rejects_partial_misleading_evidence(tmp_path):
    new_project(tmp_path)

    def broken(request):
        out = renderer(request)
        out["conditions"]["pixels"] = 16
        return out

    result = measure(tmp_path, renderer, broken, build="v2")
    assert result["exit_code"] == 2 and "conditions changed" in result["reason"]
    assert not (tmp_path / "runs/performance/report.html").exists()


def test_reject_changed_policy_tolerance_and_digest(tmp_path):
    new_project(tmp_path)

    def tamper(request):
        p = tmp_path / "performance.toml"
        p.write_text(p.read_text().replace("0.001", "0.5"))
        return renderer(request)

    result = measure(tmp_path, renderer, tamper, build="v3")
    assert "changed during" in result["reason"] and result["exit_code"] == 2
    assert not result["report"]


@pytest.mark.parametrize(
    "before,after",
    [
        ("pairs = 2", "pairs = 1"),
        ("pairs = 2", "pairs = 3"),
        ("pairs = 2", "pairs = true"),
        ("min_gain_pct = 5", "min_gain_pct = 0"),
        ("min_gain_pct = 5", "min_gain_pct = inf"),
        ("max_regression_pct = 2", "max_regression_pct = -1"),
        ('["tiny","wide"]', "[]"),
        ('["tiny","wide"]', '["tiny","tiny"]'),
        ('["tiny","wide"]', '["unknown"]'),
        ('noise = "lower"', 'noise = "slow"'),
        ('["noise"]', '["frames"]'),
        ("max_error = 0.001", "max_error = true"),
        ('identity = { gpu = "fixture", plugin = "arbitrary-1" }', "identity = {}"),
        ("conditions = { pixels = 4096 }", "conditions = { pixels = 1.3 }"),
    ],
)
def test_invalid_suite_inputs(tmp_path, before, after):
    new_project(tmp_path)
    p = tmp_path / "performance.toml"
    p.write_text(p.read_text().replace(before, after))
    with pytest.raises(ValueError):
        load(tmp_path)


def test_alternatives_reprice_all_costs_and_hold_units_fixed(tmp_path):
    initialize(tmp_path, "performance")
    suite = load(tmp_path)
    p = suite.models["prompt"]
    assert p["current"]["bound"] == "compute"
    assert p["alternatives"][0]["name"] == "matrix fp8"
    model = suite.models["single"]
    assert model["current"]["bound"] == "memory"
    assert model["alternatives"][0]["name"] == "packed"
    same = next(o for o in model["alternatives"] if o["name"] == "matrix fp8")
    assert same["floor_reduction_pct"] == 0
    # An inconsistent reference must not be converted to a negative available gap.
    rows = json.loads((tmp_path / "candidate.json").read_text())
    for t in rows["trials"]:
        if t["workload"] == "single":
            t["metrics"]["step_ms"] = 0.5 if t["arm"] == "baseline" else 0.4
    result = compare(tmp_path, rows)
    suspect = next(g for g in result["estimates"] if g["workload"] == "single")
    assert not suspect["consistent"] and "gap_ms" not in suspect
    assert "memory" in suspect["obstacles"]


def test_generic_resource_demands_do_not_require_a_model_family(tmp_path):
    initialize(tmp_path, "performance")
    path = tmp_path / "performance.toml"
    s = path.read_text().replace('config = "config.json"', "")
    lines = s.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("model = { phase"):
            lines[i] = "model = { bytes = 500000000, flops = 50000000000, dispatches = 30 }"
        if line.startswith("variants = "):
            lines[i] = "variants = { reuse = { bytes = 100000000 } }"
    path.write_text("\n".join(lines))
    example = load(path).models["busy"]
    assert example["current"]["floor_ms"] == 1
    assert example["current"]["resources_ms"] == {"memory": 1, "compute": 0.5, "dispatch": 0.09}
    best = example["alternatives"][0]
    assert best["name"] == "reuse" and best["floor_ms"] == 0.5 and best["bound"] == "compute"
    path.write_text(path.read_text().replace("bytes = 100000000", "bytes = 100000000, link_bytes = 8"))
    with pytest.raises(ValueError, match="link_gbps"):
        load(path)


def live_project(path, profile, concurrency):
    new_project(
        path,
        source="engine",
        jobs=f"""
p50_ms = "lower"
[workloads.tiny]
metric="p50_ms"
cases="cases.jsonl"
profile="base.toml"
concurrency=1
repeat=2
[workloads.wide]
metric="p50_ms"
cases="cases.jsonl"
profile="base.toml"
concurrency={concurrency}
repeat={concurrency}
""",
    )
    (path / "base.toml").write_text(profile)
    (path / "cases.jsonl").write_text('{"input":"private text","expected":"the answer"}\n')


def test_live_scripts_are_fingerprinted_and_cases_must_have_assertions(tmp_path):
    script = tmp_path / "predict.py"
    script.write_text("def predict(x): return 'the answer'")
    live_project(tmp_path, 'schema=1\nprotocol="python"\nscript="predict.py"', 1)
    sha = load(tmp_path).sha
    script.write_text("def predict(x): return 'another answer'")
    assert sha != load(tmp_path).sha
    (tmp_path / "cases.jsonl").write_text('{"input":"private text"}\n')
    with pytest.raises(ValueError, match="assertion"):
        load(tmp_path)


def test_actual_request_overlap_boundaries():
    assert peak_overlap([{"_interval": (1, 2)}, {"_interval": (2, 3)}]) == 1
    assert peak_overlap([{"_interval": (0, 3)}, {"_interval": (2, 3)}, {"_interval": (1, 5)}]) == 3


@pytest.mark.slow
def test_real_http_profile_uses_concurrency_and_omits_inputs(tmp_path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert data["sample"] == "private text"
            time.sleep(0.006 if self.path == "/candidate" else 0.08)
            body = b'{"output":"the answer"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        t = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        t.start()
        try:
            profile = (
                'schema = 1\nprotocol = "http"\nurl = "http://127.0.0.1:'
                + str(server.server_port)
                + '/reference"\nrequest={sample="$input"}\noutput="output"\n'
            )
            live_project(tmp_path, profile, 3)
            candidate = tmp_path / "v2.toml"
            candidate.write_text(profile.replace("/reference", "/candidate"))
            mapping = tmp_path / "variants.toml"
            mapping.write_text('[profiles]\ntiny="v2.toml"\nwide="v2.toml"')
            result = compare(tmp_path, mapping, build="v2")
            assert result["verdict"] == "improved", result["reason"]
            for f in (tmp_path / "runs").rglob("*"):
                if f.is_file():
                    content = f.read_text()
                    assert "private text" not in content and "the answer" not in content
        finally:
            server.shutdown()
            t.join(timeout=2)


def test_engine_capability_filter(tmp_path):
    initialize(tmp_path, "performance")
    path = tmp_path / "performance.toml"
    path.write_text(
        path.read_text().replace("[calibration]", '[calibration]\nengine_dtypes=["fp16"]\ngraph_replay=false')
    )
    suite = load(path)
    assert suite.models["prompt"]["alternatives"] == []
    assert [x["name"] for x in suite.models["single"]["alternatives"]] == ["packed"]
    path.write_text(path.read_text().replace('engine_dtypes=["fp16"]', 'engine_dtypes=["fp8"]'))
    with pytest.raises(ValueError, match="engine_dtypes"):
        load(path)


def test_per_workload_gain_and_metric_loss_budget(tmp_path):
    new_project(tmp_path)
    p = tmp_path / "performance.toml"
    p.write_text(
        p.read_text().replace("[workloads.wide]", "[workloads.wide]\nmin_gain_pct=6\nlimits={noise=0}")
    )
    result = measure(tmp_path, renderer, renderer, build="v2")
    assert result["verdict"] == "regression"
    outcomes = {r["key"]: r["status"] for r in result["rows"]}
    assert outcomes == {
        "tiny.frames": "gain",
        "tiny.noise": "protected",
        "wide.frames": "shortfall",
        "wide.noise": "regression",
    }
    p.write_text(p.read_text().replace("limits={noise", "limits={typo"))
    with pytest.raises(ValueError, match="unknown"):
        load(p)


def test_options_cover_only_the_steps_they_can_price(tmp_path):
    from gpu_lab.perf.gaps import opportunities

    initialize(tmp_path, "performance")
    suite = load(tmp_path)
    paths = opportunities(suite.describe(), suite.models.values())
    assert paths[0]["name"] == "packed" and paths[0]["lower_targets"] == ["single", "busy"]
    assert set(paths[0]["unpriced"]) == {"image", "prompt", "draft"}
    matrix = next(v for v in paths if v["name"] == "matrix fp8")
    assert matrix["lower"] == ["prompt"] and not matrix["lower_targets"]
    assert matrix["unchanged"] == ["single", "busy"]
    next_goal = opportunities(suite.describe("ingestion"), suite.models.values())
    assert next_goal[0]["name"] == "matrix fp8" and next_goal[0]["lower_targets"] == ["prompt"]
    r = compare(tmp_path, tmp_path / "candidate.json", screen=True, only=["busy"])
    assert r["opportunities"][0]["lower_targets"] == ["busy"]
    assert "single" in r["opportunities"][0]["unpriced"]


def test_first_wrong_arm_stops_immediately_and_keeps_evidence(tmp_path):
    new_project(tmp_path)

    def wrong(request):
        return {**renderer(request), "error": 0.01}

    def unexpected(_):
        pytest.fail("must not time a second arm after failure")

    r = measure(tmp_path, wrong, unexpected, build="wrong")
    assert r["first_blocker"] == {"workload": "tiny", "passed": False, "limit": 0.001, "max_error": 0.01}
    assert r["verdict"] == "incorrect" and not r["rows"] and not r["estimates"]
    raw = json.loads((tmp_path / "runs/performance/attempts" / r["attempt"] / "measurements.json").read_text())
    assert list(raw["tiny"][0]) == ["baseline"]


def test_only_status_repairs_the_saved_html(tmp_path):
    new_project(tmp_path)
    assert measure(tmp_path, renderer, renderer, build="v2")["promoted"]
    page = tmp_path / "runs/performance/report.html"
    page.unlink()
    assert not measure(tmp_path, renderer, renderer, build="v2", screen=True)["promoted"]
    assert not page.exists()


def test_identical_live_deployment_cannot_earn_a_target_win(tmp_path):
    initialize(tmp_path, "comparison")
    with pytest.raises(ValueError, match="same engine profile"):
        compare(tmp_path, tmp_path / "reference.toml", build="renamed-stable")
    assert not (tmp_path / "runs").exists()


def test_guarded_device_must_stay_the_same_across_checks(tmp_path, monkeypatch):
    from gpu_lab.engines import guarded

    initialize(tmp_path, "comparison")
    suite = tmp_path / "performance.toml"
    suite.write_text(suite.read_text() + '\n[device]\nbackend="amd"\npci="0000:01:00.0"\n')
    gpu = {"backend": "amd", "pci": "0000:01:00.0", "arch": "test1"}

    def emulate(job, args):
        count = len(job.cases) * job.options["repeat"]
        candidate = job.profile.settings["script"] == "candidate.py"
        ms = 5 if candidate else 10
        return {
            "device": gpu,
            "exit_code": 0,
            "samples": [{} for _ in range(count)],
            "metrics": {
                "peak_in_flight": 1,
                "requests": count,
                "assertions": count,
                "mismatches": 0,
                "p50_ms": ms,
                "p95_ms": ms,
                "requests_per_s": 1000 / ms,
            },
        }

    monkeypatch.setattr(guarded, "run_guarded", emulate)
    assert compare(tmp_path, tmp_path / "candidate.toml")["promoted"]
    gpu["arch"] = "test2"
    result = compare(tmp_path, tmp_path / "candidate.toml")
    assert result["verdict"] == "error" and "device identity" in result["reason"]
