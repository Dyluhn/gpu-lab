"""Check actual HTTP requests, process lifetimes, assertions and saved reports on a CPU."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from gpu_lab.cli import main
from gpu_lab.contract.engine.fake_server import FakeServer
from gpu_lab.engines.profile import load_cases, validate_profile
from gpu_lab.engines.runner import matches, summary
from gpu_lab.workflow.cli import initialize
from gpu_lab.workflow.results import read_report


def call(capsys, *args, code=0):
    status = main([*map(str, args), "--json"])
    out, err = capsys.readouterr()
    assert status == code, (out, err)
    assert not err
    return json.loads(out)


@pytest.fixture
def api():
    calls = []

    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body, self.headers))
            data, code = self.server.reply(body)
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        server.calls = calls
        server.url = "http://127.0.0.1:" + str(server.server_port)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=3)


@pytest.mark.parametrize("template", ["engine", "openai", "ollama", "http"])
def test_engine_templates_preflight_without_io(template, tmp_path, capsys, monkeypatch):
    folder = tmp_path / "Lab's example"
    call(capsys, "init", folder, "--template", template)
    monkeypatch.chdir(tmp_path)
    before = sorted(tmp_path.rglob("*"))
    plan = call(capsys, "run", folder, "--dry-run")
    assert plan["verdict"] == "planned"
    assert plan["steps"][0]["command"][:2] == ["gpu-lab", "engine"]
    assert sorted(tmp_path.rglob("*")) == before


def test_stdio_end_to_end_and_limits(tmp_path, capsys):
    project = initialize(tmp_path / "case with spaces", "engine")
    result = call(capsys, "run", project, "--out", tmp_path / "ok")
    row = result["steps"][0]
    assert row["metrics"]["requests"] == row["metrics"]["assertions"] == 9
    assert row["metrics"]["mismatches"] == 0
    assert read_report(tmp_path / "ok")["verdict"] == "pass"
    assert "Answers matched" in (tmp_path / "ok/report.html").read_text()
    project.write_text(project.read_text() + "\nlimits = { min_tokens_per_s = 1 }\n")
    missing = call(capsys, "run", project, "--out", tmp_path / "unavailable", code=3)
    assert "min_tokens_per_s" in missing["steps"][0]["detail"]
    assert read_report(tmp_path / "unavailable")["verdict"] == "incomplete"
    project.write_text(project.read_text().replace("min_tokens_per_s = 1", "max_p95_ms = 0"))
    failed = call(capsys, "run", project, "--out", tmp_path / "slow", code=1)
    assert failed["steps"][0]["checks"][0]["passed"] is False
    cases = project.parent / "cases.jsonl"
    cases.write_text('{"input":"private text","expected":"different"}\n')
    mismatch = call(capsys, "run", project, "--out", tmp_path / "failure", code=1)
    assert mismatch["steps"][0]["metrics"]["mismatches"] == 3
    for f in (tmp_path / "failure").rglob("*"):
        if f.is_file():
            assert "private text" not in f.read_text()


@pytest.mark.parametrize("protocol", ["openai", "completions"])
@pytest.mark.parametrize("stream", [False, True])
def test_openai_chat_and_completions_use_real_local_streams(protocol, stream, capsys):
    with FakeServer() as server:
        result = call(
            capsys,
            "engine",
            "--url",
            server.url + "/v1/",
            "--model",
            "toy",
            "--protocol",
            protocol,
            "--max-tokens",
            4,
            "--prompt",
            "private prompt",
            "--repeat",
            3,
            "--concurrency",
            2,
            "--warmup",
            1,
            *(["--stream"] if stream else []),
        )
    assert "private prompt" not in json.dumps(result)
    assert result["metrics"]["requests"] == 3
    assert result["metrics"]["output_tokens"] == 12
    assert ("first_chunk_p95_ms" in result["metrics"]) is stream
    assert [row["id"] for row in result["samples"]] == [2, 3, 4]


def test_ollama_native_stream_and_usage(api, capsys):
    api.reply = lambda _: (
        b'{"response":"ab","done":false}\n{"response":"c","done":true,"eval_count":8}\n',
        200,
    )
    got = call(
        capsys,
        "engine",
        "--protocol",
        "ollama",
        "--url",
        api.url,
        "--model",
        "test",
        "--prompt",
        "go",
        "--stream",
        "--max-tokens",
        8,
    )
    path, data, _ = api.calls[0]
    assert path == "/api/generate"
    assert data == {"stream": True, "model": "test", "prompt": "go", "options": {"num_predict": 8}}
    assert got["metrics"]["output_tokens"] == 8
    assert "first_chunk_p95_ms" in got["metrics"]


def test_custom_json_adapter_numbers_auth_and_no_secret_output(api, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TEST_BEARER", "value-not-saved")
    monkeypatch.setenv("TEST_KEY", "more-private")
    p = tmp_path / "engine.toml"
    p.write_text(f"""
schema = 1
protocol = "http"
url = "{api.url}/inference/"
api_key_env = "TEST_BEARER"
headers_env = {{ "X-Test-Key" = "TEST_KEY" }}
model = "encoder"
request = {{ data = ["$input"], model = "$model", budget = "$max_tokens" }}
output = "results.0.vector"
tokens = "meta.generated"
""")
    c = tmp_path / "data.jsonl"
    c.write_text('{"input":{"contents":"$model"},"expected":[1.04,3.0],"atol":0.05}\n')
    api.reply = lambda _: (b'{"results":[{"vector":[1,3]}],"meta":{"generated":7}}', 200)
    out = tmp_path / "result"
    got = call(capsys, "engine", "--profile", p, "--cases", c, "--max-tokens", 7, "--out", out)
    path, data, headers = api.calls[0]
    assert path == "/inference/" and data == {
        "data": [{"contents": "$model"}],
        "model": "encoder",
        "budget": 7,
    }
    assert headers["Authorization"] == "Bearer value-not-saved" and headers["X-Test-Key"] == "more-private"
    assert got["metrics"]["output_tokens"] == 7 and got["metrics"]["mismatches"] == 0
    stored = (out / "result.json").read_text()
    assert json.loads(stored) == got
    for value in ("value-not-saved", "more-private", "contents", api.url):
        assert value not in stored
    api.reply = lambda _: (b'{"error":"value-not-saved"}', 403)
    result = call(capsys, "engine", "--profile", p, "--cases", c, code=2)
    assert result["reason"] == "HTTP 403" and "value-not-saved" not in json.dumps(result)


@pytest.mark.parametrize(
    "framing,raw",
    [
        (
            "sse",
            b': heartbeat\n\ndata: {"delta":"a",\ndata: "token":1}\n\ndata: {"delta":"b","token":2}\n\ndata: [DONE]\n\n',
        ),
        ("ndjson", b'{"delta":"a"}\n{"delta":"b","complete":true,"token":2}\n'),
    ],
)
def test_custom_stream(api, framing, raw, capsys, tmp_path):
    path = tmp_path / "profile.toml"
    path.write_text(
        f"""
schema = 1
protocol = "http"
url = "{api.url}/stream"
request = {{ q = "$input" }}
output = "delta"
tokens = "token"
framing = "{framing}"
"""
        + ('done = "complete"\n' if framing == "ndjson" else "")
    )
    cases = tmp_path / "cases"
    cases.write_text('{"input":"x","expected":"ab"}\n')
    api.reply = lambda _: (raw, 200)
    got = call(capsys, "engine", "--profile", path, "--cases", cases)
    assert got["metrics"]["output_tokens"] == 2 and got["metrics"]["assertions"] == 1
    assert got["metrics"]["first_chunk_p95_ms"] <= got["metrics"]["p95_ms"]


@pytest.mark.parametrize(
    "data,stream",
    [
        (b'{"choices":[]}', False),
        (b'{"error":"bad secret"}', False),
        (b'{"choices":[{"message":{"content":"a"}}],"usage":{"completion_tokens":true}}', False),
        (b'{"choices":[{"message":{"content":null}}]}', False),
        (b'data: {"choices":[{"delta":{"content":"not finished"}}]}\n\n', True),
        (b'data: {"error":"bad secret"}\n\ndata: [DONE]\n\n', True),
        (b"data: [DONE]\n\n", True),
        (b"invalid", False),
    ],
)
def test_malformed_responses_never_pass_or_leak(api, data, stream, capsys):
    api.reply = lambda _: (data, 200)
    got = call(
        capsys,
        "engine",
        "--url",
        api.url,
        "--model",
        "x",
        "--prompt",
        "go",
        *(["--stream"] if stream else []),
        code=2,
    )
    assert "bad secret" not in json.dumps(got)
    assert got["verdict"] == "error"


def local_profile(tmp_path, script, protocol="stdio"):
    p = tmp_path / "engine.toml"
    p.write_text(
        f'schema = 1\nprotocol = "{protocol}"\ncommand = ["$python", "worker file.py", "two words"]\n'
    )
    (tmp_path / "worker file.py").write_text(script)
    return p


def test_adapter_process_lifetime_and_chunks(tmp_path, capsys):
    p = local_profile(
        tmp_path,
        """
import json, sys
for n, text in enumerate(sys.stdin, 1):
    request = json.loads(text)
    assert request['id'] == n and request['input'] == 'go'
    print(json.dumps({'id': n, 'delta': 'test'}))
    print(json.dumps({'id': n, 'done': True, 'output_tokens': 3}), flush=True)
""",
    )
    got = call(capsys, "engine", "--profile", p, "--prompt", "go", "--repeat", 3, "--warmup", 1)
    assert got["metrics"]["output_tokens"] == 9 and "first_chunk_p95_ms" in got["metrics"]
    call(capsys, "engine", "--profile", p, "--prompt", "go", "--repeat", 3, "--concurrency", 2, code=2)


def test_once_per_request_gets_literal_argv_and_stdin(tmp_path, capsys):
    p = local_profile(
        tmp_path,
        """
import sys, os
assert sys.argv[1:] == ['two words']
assert os.environ["GPU_LAB_MAX_TOKENS"] == "21"
print(sys.stdin.read().strip().upper())
""",
        "command",
    )
    c = tmp_path / "cases"
    c.write_text('{"input":"a$() \\u2603","expected":"A$() \\u2603"}\n')
    got = call(
        capsys, "engine", "--profile", p, "--cases", c, "--max-tokens", 21, "--repeat", 3, "--concurrency", 2
    )
    assert got["metrics"]["assertions"] == 3 and "tokens_per_s" not in got["metrics"]


@pytest.mark.parametrize(
    "script",
    [
        "print('not json')",
        'print(\'{"id": 3, "output": "hello"}\')',
        'print(\'{"id": 1, "error": "private"}\')',
        "raise RuntimeError('private')",
        'print(\'{"id": 1, "output": "hello", "output_tokens": -1}\')',
        'print(\'{"id": 1, "delta": "not finished"}\')',
    ],
)
def test_bad_adapter_reply(tmp_path, capsys, script):
    path = local_profile(tmp_path, "input()\n" + script)
    got = call(capsys, "engine", "--profile", path, "--prompt", "private", code=2)
    assert "private" not in json.dumps(got)


def test_timeout_reaps_local_process(tmp_path, capsys):
    path = local_profile(tmp_path, "import time\ntime.sleep(20)")
    start = time.monotonic()
    data = call(capsys, "engine", "--profile", path, "--prompt", "test", "--timeout", 0.05, code=2)
    assert "timed out" in data["reason"] and time.monotonic() - start < 5


@pytest.mark.parametrize(
    "options",
    [
        {"url": "https://me:pass@localhost"},
        {"url": "http://localhost?a=secret"},
        {"url": "http://localhost:99999"},
        {"model": []},
        {"api_key_env": "the key"},
        {"headers_env": {"Host": "MY_HOST"}},
        {"headers_env": {"a": "FIRST", "A": "SECOND"}},
        {"options": {"stream": True}},
        {"options": {"temperature": float("nan")}},
        {"protocol": "custom"},
        {"protocol": "http", "request": {"text": "literal"}},
        {"protocol": "http", "request": {"q": "$input"}, "output": "..field"},
        {"stream": "true"},
        {"schema": True},
        {"include_usage": True},
        {"command": ["wrong"]},
    ],
)
def test_invalid_profile_options(options):
    cfg = {"schema": 1, "protocol": "openai", "model": "x", "url": "https://example.org", **options}
    with pytest.raises(ValueError):
        validate_profile(cfg, Path.cwd(), "")


@pytest.mark.parametrize(
    "raw",
    [
        b"{}",
        b'{"input":null}',
        b'{"input":"one","input":"two"}',
        b'{"input":NaN}',
        b'{"input":"text","expected":"hi","contains":"hi"}',
        b'{"input":"x","atol":0.3}',
        b"",
    ],
)
def test_unusable_inputs_refused_before_launch(raw):
    with pytest.raises(ValueError):
        load_cases(raw, "http")


def test_aggregate_metrics_and_structured_comparison():
    assert matches([{"z": [1, 2.5]}], [{"z": [1.01, 2.49]}], 0.02)
    assert not matches([{"z": [True]}], [{"z": [1]}], 0)
    samples = [{"latency_ms": v, "output_tokens": 10, "first_chunk_ms": v / 2} for v in range(1, 21)]
    result = summary(samples, 4)
    assert result["p50_ms"] == 10 and result["p95_ms"] == 19 and result["p99_ms"] == 20
    assert result["first_chunk_p95_ms"] == 9.5 and result["tokens_per_s"] == 50
    samples[0].pop("output_tokens")
    assert "tokens_per_s" not in summary(samples, 4)


@pytest.mark.parametrize(
    ("mode", "count", "stream"),
    [
        ("return [0.5, 0.25]", None, False),
        ("return 'answer', 4", 4, False),
        ("yield 'an'; yield 'swer'; return 2", 2, True),
    ],
)
def test_python_sdk_hook_once_and_protocol(mode, count, stream, tmp_path, capsys):
    project = initialize(tmp_path / "my SDK", "python")
    p = project.parent
    (p / "predict.py").write_text(f"""
import os
os.write(1, b'private startup diagnostics')
with open('calls', 'a') as f:
    f.write('start')
def predict(request):
    assert request['max_tokens'] == 24
    assert request['model'] == 'example-linear'
    print("private log")
    {mode}
""")
    data = call(
        capsys,
        "engine",
        "--profile",
        p / "engine.toml",
        "--prompt",
        "go",
        "--max-tokens",
        24,
        "--warmup",
        1,
        "--repeat",
        4,
    )
    assert (p / "calls").read_text() == "start"
    assert "private" not in json.dumps(data)
    assert data["metrics"].get("output_tokens") == (count * 4 if count else None)
    assert ("first_chunk_p95_ms" in data["metrics"]) is stream


def test_python_template_accepts_foreign_interpreter(tmp_path, capsys):
    import sys

    project = initialize(tmp_path / "python", "python")
    profile = project.parent / "engine.toml"
    profile.write_text(profile.read_text() + f"\ninterpreter = {json.dumps(sys.executable)}\n")
    result = call(capsys, "run", project, "--out", tmp_path / "results")
    assert result["steps"][0]["metrics"]["assertions"] == 6
    (project.parent / "predict.py").unlink()
    call(capsys, "run", project, "--dry-run", code=2)


def test_local_guard_cannot_pin_a_remote_host(capsys):
    got = call(
        capsys,
        "engine",
        "--url",
        "https://example.org",
        "--model",
        "m",
        "--prompt",
        "sample",
        "--device",
        "0",
        "--dry-run",
        code=2,
    )
    assert "HTTP server owns" in got["reason"]


def test_valid_endpoint_path_is_not_duplicated(api, capsys):
    api.reply = lambda _: (b'{"choices":[{"message":{"content":"OK"}}]}', 200)
    call(
        capsys,
        "engine",
        "--url",
        api.url + "/extra/v1/chat/completions",
        "--model",
        "example",
        "--prompt",
        "go",
    )
    assert api.calls[0][0] == "/extra/v1/chat/completions"


def test_duplicate_adapter_reply_in_same_frame_is_an_error(tmp_path, capsys):
    path = local_profile(
        tmp_path,
        r"""
import sys
input()
sys.stdout.write('{"id":1,"output":"ok"}\n{"id":1,"error":true}\n')
""",
    )
    got = call(capsys, "engine", "--profile", path, "--prompt", "request", code=2)
    assert "unexpected data" in got["reason"]


def test_large_full_duplex_command(tmp_path, capsys):
    path = local_profile(
        tmp_path,
        """
import sys
while chunk := sys.stdin.buffer.read(4096):
    sys.stdout.buffer.write(chunk.upper())
    sys.stdout.buffer.flush()
""",
        "command",
    )
    cases = tmp_path / "large.jsonl"
    cases.write_text(json.dumps({"input": "a" * 300000, "expected": "A" * 300000}))
    result = call(capsys, "engine", "--profile", path, "--cases", cases, "--timeout", 3)
    assert result["metrics"]["mismatches"] == 0


def test_stream_stops_and_no_pending_command_on_concurrent_error(tmp_path, capsys):
    path = local_profile(
        tmp_path,
        """
import sys, time
if sys.stdin.readline().strip() == "slow":
    time.sleep(10)
else:
    sys.exit(4)
""",
        "command",
    )
    cases = tmp_path / "cases"
    cases.write_text('{"input":"slow"}\n{"input":"stop"}\n')
    then = time.monotonic()
    result = call(
        capsys, "engine", "--profile", path, "--cases", cases, "--timeout", 8, "--concurrency", 2, code=2
    )
    assert "exited 4" in result["reason"] and time.monotonic() - then < 5


def test_embedded_api_keeps_thread_and_inputs_and_creates_no_files(tmp_path, monkeypatch):
    from gpu_lab.engines import evaluate

    caller = threading.get_ident()
    monkeypatch.chdir(tmp_path)
    seen = []
    source = [{"input": {"x": [3]}, "expected": [6]}]

    def predict(request):
        assert threading.get_ident() == caller
        seen.append(request["id"])
        return [request["input"]["x"].pop() * 2], 1

    result = evaluate(predict, source, warmup=2, repeat=4)
    assert seen == list(range(1, 7)) and source[0]["input"]["x"] == [3]
    assert result["verdict"] == "pass" and result["metrics"]["assertions"] == 4
    assert result["metrics"]["output_tokens"] == 4 and result["timeout"] is None
    assert not list(tmp_path.iterdir())


def test_embedded_api_streams_and_sanitizes(tmp_path):
    from gpu_lab.engines import evaluate

    path = tmp_path / "cases.jsonl"
    path.write_text('{"input":"private prompt","expected":"yes"}\n')

    def predict(request):
        assert request["model"] == "toy"
        yield "y"
        yield "es"
        return 1

    result = evaluate(predict, path, model="toy")
    assert result["exit_code"] == 0 and "first_chunk_p95_ms" in result["metrics"]
    assert "private" not in json.dumps(result)

    def broken(request):
        raise RuntimeError("private")

    result = evaluate(broken, path)
    assert result["exit_code"] == 2 and "private" not in json.dumps(result)
    assert evaluate(lambda req: "no", path)["exit_code"] == 1
    assert evaluate(lambda req: float("nan"), path)["exit_code"] == 2


def test_multiturn_chat_and_whole_custom_body(api, tmp_path, capsys):
    history = [{"role": "system", "content": "Keep it brief."}, {"role": "user", "content": "Hi"}]
    cases = tmp_path / "history.jsonl"
    cases.write_text(json.dumps({"input": history, "expected": "OK"}))
    api.reply = lambda _: (b'{"choices":[{"message":{"content":"OK"}}]}', 200)
    call(capsys, "engine", "--url", api.url, "--model", "example", "--cases", cases)
    assert api.calls[0][1]["messages"] == history
    profile = tmp_path / "custom.toml"
    profile.write_text(
        f'schema=1\nprotocol="http"\nurl="{api.url}/custom"\nrequest="$input"\noutput="answer"'
    )
    api.reply = lambda _: (b'{"answer":"OK"}', 200)
    call(capsys, "engine", "--profile", profile, "--cases", cases)
    assert api.calls[1][1] == history


@pytest.mark.parametrize("value", [[], {}, [1], [{"role": "user"}], [{"content": "hello"}]])
def test_chat_needs_messages_or_text(value):
    with pytest.raises(ValueError, match="messages"):
        load_cases(json.dumps({"input": value}).encode(), "openai")
