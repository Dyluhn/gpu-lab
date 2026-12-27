"""A stdlib OpenAI-compatible fake server for the contract's controls (tests/test_contract_controls.py).

  python3 -m gpu_lab.contract.engine.fake_server --port 8000 [--fault cache_off slow_at=4 ...]

Serves /v1/completions and /v1/chat/completions (stream and not, stream_options.include_usage, logprobs in both
styles, n, stop, max_tokens, seed, ignore_eos, response_format json_schema, tools with tool_choice), /v1/models
(with max_model_len), /metrics (vLLM names), /stats (radiance's pass and link counters) and /health. The toy model
and the fault switches are in fake_model.py."""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from gpu_lab.contract.engine.fake_model import VOCAB, Engine, Seq, Timing, instance, parse_faults

STREAM_IDLE_S = 60
SPLIT = "\x00SPLIT\x00"   # placeholder a bad_utf8 event's raw bytes replace


class BadRequest(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _lp_completions(entries) -> dict:
    offsets, at = [], 0
    for text, _, _ in entries:
        offsets.append(at)
        at += len(text)
    return {"tokens": [t for t, _, _ in entries], "token_logprobs": [lp for _, lp, _ in entries],
            "top_logprobs": [dict(top) for _, _, top in entries], "text_offset": offsets}


def _lp_chat(entries) -> dict:
    def item(t, lp):
        return {"token": t, "logprob": lp, "bytes": list(t.encode())}
    return {"content": [{**item(t, lp), "top_logprobs": [item(c, x) for c, x in top]} for t, lp, top in entries]}


class Handler(BaseHTTPRequestHandler):
    server_version = "fake-openai/1"

    def log_message(self, *args) -> None:
        pass

    @property
    def fake(self) -> FakeServer:
        return self.server.fake

    def _json(self, status: int, obj: dict) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": {"message": message, "type": "BadRequestError", "code": status}})

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": self.fake.model, "object": "model", "created": 0,
                                                          "owned_by": "fake",
                                                          "max_model_len": self.fake.max_model_len}]})
        elif self.path == "/metrics":
            with self.fake.lock:
                self.fake.metrics_requests += 1
            if not self.fake.metrics:
                self._error(404, f"no route {self.path}")
                return
            data = self.fake.engine.metrics_text(self.fake.model).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/stats" and "no_graph_counter" not in self.fake.faults:
            self._json(200, self.fake.engine.stats())
        elif self.path == "/health":
            self._json(200, {})
        else:
            self._error(404, f"no route {self.path}")

    def do_POST(self) -> None:
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if self.path == "/v1/completions":
                self._generate(body, chat=False)
            elif self.path == "/v1/chat/completions" and "chat_404" not in self.fake.faults:
                self._generate(body, chat=True)
            else:
                self._error(404, f"no route {self.path}")
        except BadRequest as e:
            self._error(e.status, str(e))
        except ValueError as e:
            self._error(400, f"bad request: {e}")

    def _tokens(self, body: dict, chat: bool) -> list[str]:
        if chat:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise BadRequest(400, "messages must be a non-empty list")
            return " ".join(f"{m.get('role')}: {m.get('content') or ''}" for m in messages).split()
        prompt = body.get("prompt")
        if isinstance(prompt, list) and prompt and all(isinstance(i, int) and not isinstance(i, bool) for i in prompt):
            if "no_token_ids" in self.fake.faults:
                raise BadRequest(400, "prompt must be a string")
            return [VOCAB[i % len(VOCAB)] for i in prompt]
        if isinstance(prompt, list) and len(prompt) == 1:
            prompt = prompt[0]
        if not isinstance(prompt, str) or not prompt.split():
            raise BadRequest(400, "prompt must be a non-empty string or a list of token ids")
        return prompt.split()

    def _seqs(self, body: dict, tokens: list[str], chat: bool) -> list[Seq]:
        f = self.fake.faults
        if "ignore_eos" in body and "no_ignore_eos" in f:
            raise BadRequest(400, "Unrecognized request argument: ignore_eos")
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or 16
        if not isinstance(max_tokens, int) or max_tokens < 1:
            raise BadRequest(400, f"max_tokens {max_tokens!r} must be a positive integer")
        if len(tokens) + max_tokens > self.fake.max_model_len:
            raise BadRequest(400, f"This model's maximum context length is {self.fake.max_model_len} tokens. "
                                  f"However, you requested {len(tokens) + max_tokens} tokens.")
        if chat:
            k = (body.get("top_logprobs") or 0) if body.get("logprobs") else None
        else:
            k = body.get("logprobs")
        k = None if "no_logprobs" in f else k
        seed = None if "seed_ignored" in f else body.get("seed")
        stop = body.get("stop") or ()
        stop = (stop,) if isinstance(stop, str) else tuple(stop)
        n = 1 if body.get("stream") or "n_one" in f else int(body.get("n") or 1)
        return [Seq(tokens, max_tokens, float(body.get("temperature", 1.0)),
                    None if seed is None else seed + i, stop, k) for i in range(n)]

    def _generate(self, body: dict, chat: bool) -> None:
        every = self.fake.faults.get("error_every")
        if every and body.get("stream"):
            with self.fake.lock:
                self.fake.streams += 1
                if self.fake.streams % every == 0:
                    raise BadRequest(500, f"injected error (error_every={every})")
        tokens = self._tokens(body, chat)
        seqs = self._seqs(body, tokens, chat)
        if chat and self._special(body, tokens):
            return
        for seq in seqs:
            self.fake.engine.submit(seq)
        if body.get("stream"):
            self._stream(seqs[0], body, chat, len(tokens))
            return
        for seq in seqs:
            if not seq.done.wait(STREAM_IDLE_S * 10):
                raise BadRequest(500, "generation timed out")
        choices = [self._choice(i, s, chat) for i, s in enumerate(seqs)]
        self._json(200, self._envelope(chat, False, choices, self._usage(seqs, len(tokens))))

    def _envelope(self, chat: bool, chunk: bool, choices: list, usage: dict | None) -> dict:
        kind = ("chat.completion.chunk" if chunk else "chat.completion") if chat else "text_completion"
        out = {"id": f"fake-{id(choices)}", "object": kind, "created": int(time.time()), "model": self.fake.model,
               "choices": choices}
        if usage is not None and "no_usage" not in self.fake.faults:
            out["usage"] = usage
        return out

    def _usage(self, seqs: list[Seq], prompt_tokens: int) -> dict:
        done = sum(len(s.out) for s in seqs)
        return {"prompt_tokens": prompt_tokens, "completion_tokens": done, "total_tokens": prompt_tokens + done,
                "prompt_tokens_details": {"cached_tokens": seqs[0].cached}}

    def _choice(self, i: int, s: Seq, chat: bool) -> dict:
        text = "" if "empty_text" in self.fake.faults and not chat else s.text
        if chat:
            lp = _lp_chat(s.entries) if s.logprobs is not None else None
            return {"index": i, "message": {"role": "assistant", "content": text}, "logprobs": lp,
                    "finish_reason": s.finish}
        lp = _lp_completions(s.entries) if s.logprobs is not None else None
        return {"index": i, "text": text, "logprobs": lp, "finish_reason": s.finish}

    def _special(self, body: dict, tokens: list[str]) -> bool:
        """response_format json_schema and forced tool calls, answered at once without the engine."""
        f, fmt = self.fake.faults, body.get("response_format") or {}
        message, finish = None, "stop"
        if fmt.get("type") == "json_schema" and "no_json_schema" not in f:
            message = {"role": "assistant", "content": json.dumps(instance(fmt["json_schema"]["schema"]))}
        choice = body.get("tool_choice")
        if body.get("tools") and isinstance(choice, dict) and "no_tools" not in f:
            name = choice["function"]["name"]
            tool = next(t for t in body["tools"] if t["function"]["name"] == name)
            arguments = json.dumps(instance(tool["function"].get("parameters") or {}))
            message = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_0", "type": "function", "function": {"name": name, "arguments": arguments}}]}
            finish = "tool_calls"
        if message is None:
            return False
        usage = {"prompt_tokens": len(tokens), "completion_tokens": 8, "total_tokens": len(tokens) + 8}
        self._json(200, self._envelope(True, False, [{"index": 0, "message": message, "finish_reason": finish}],
                                       usage))
        return True

    def _event(self, obj: dict, raw: bytes | None = None) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode()
        if raw is not None:
            data = data.replace(json.dumps(SPLIT, ensure_ascii=False)[1:-1].encode(), raw)
        self.wfile.write(b"data: " + data + b"\n\n")
        self.wfile.flush()

    def _delta(self, s: Seq, chat: bool, entries: list, text: str, finish: str | None) -> None:
        def chunk(t):
            if chat:
                lp = _lp_chat(entries) if s.logprobs is not None else None
                choice = {"index": 0, "delta": {"content": t}, "logprobs": lp, "finish_reason": finish}
            else:
                lp = _lp_completions(entries) if s.logprobs is not None else None
                choice = {"index": 0, "text": t, "logprobs": lp, "finish_reason": finish}
            return self._envelope(chat, True, [choice], None)
        data = text.encode()
        wide = next((i for i, b in enumerate(data) if b >= 0x80), None)
        if "bad_utf8" in self.fake.faults and wide is not None:   # cut inside a multibyte character
            self._event(chunk(SPLIT), data[:wide + 1])
            self._event(chunk(SPLIT), data[wide + 1:])
        else:
            self._event(chunk(text))

    def _stream(self, s: Seq, body: dict, chat: bool, prompt_tokens: int) -> None:
        usage = bool((body.get("stream_options") or {}).get("include_usage"))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        events = 0
        try:
            if chat:
                self._event(self._envelope(True, True, [{"index": 0, "delta": {"role": "assistant", "content": ""},
                                                         "finish_reason": None}], None))
            while True:
                try:
                    entries, text, finish = s.events.get(timeout=STREAM_IDLE_S)
                except queue.Empty:
                    self.fake.engine.cancel(s)
                    return
                events += 1
                if not ("stream_drop" in self.fake.faults and events == 3):
                    self._delta(s, chat, entries, text, finish)
                if finish:
                    break
            if usage:
                self._event(self._envelope(chat, True, [], self._usage([s], prompt_tokens)))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.fake.engine.cancel(s)


class _HTTPServer(ThreadingHTTPServer):
    request_queue_size = 128   # the stdlib's 5 resets connections when a check opens 16 at once
    daemon_threads = True


class FakeServer:
    """The fake on 127.0.0.1 (port 0 = any free port); start() returns its URL. Also a context manager."""

    def __init__(self, faults=(), *, port: int = 0, host: str = "127.0.0.1", model: str = "toy",
                 max_model_len: int = 4096, max_num_seqs: int = 64, spec_depth: int = 0,
                 timing: Timing = Timing(), cache_blocks: int = 4096, kv_blocks: int = 8192,
                 metrics: bool = True):
        self.faults, self.model, self.max_model_len = parse_faults(faults), model, max_model_len
        self.metrics, self.metrics_requests = metrics, 0
        self.timing, self.lock, self.streams = timing, threading.Lock(), 0   # streams: counted for error_every
        self.engine = Engine(self.faults, timing, max_model_len, max_num_seqs, spec_depth, cache_blocks, kv_blocks)
        self.httpd = _HTTPServer((host, port), Handler)
        self.httpd.fake = self
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02},
                                       name="fake-http", daemon=True)

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> str:
        self.engine.start()
        self.thread.start()
        return self.url

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.engine.stop()

    def __enter__(self) -> FakeServer:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="fake_server", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--model", default="toy")
    p.add_argument("--fault", nargs="+", action="extend", default=[], metavar="NAME[=N]")
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--spec-depth", type=int, default=0)
    p.add_argument("--kv-blocks", type=int, default=8192,
                   help="KV capacity in 16-token blocks (default 8192). A small KV (e.g. 192 = 3072 tokens) exercises the "
                        "preemption check; run it as its own --only preemption pass, since it starves the decode check")
    p.add_argument("--no-metrics", action="store_true", help="disable GET /metrics (return 404)")
    args = p.parse_args(argv)
    try:
        server = FakeServer(args.fault, port=args.port, host=args.host, model=args.model,
                            max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
                            spec_depth=args.spec_depth, kv_blocks=args.kv_blocks, metrics=not args.no_metrics)
    except (ValueError, OSError) as e:
        print(f"fake_server: {e}", file=sys.stderr)
        return 2
    server.engine.start()
    print(f"fake server on {server.url} (faults: {', '.join(args.fault) or 'none'})", flush=True)
    try:
        server.httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.httpd.server_close()
        server.engine.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
