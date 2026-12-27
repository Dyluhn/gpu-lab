"""Local engine transports. Only a trusted, explicit argv can start a child process."""

from __future__ import annotations

import contextlib
import json
import os
import selectors
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from gpu_lab.engines.profile import MAX_BYTES, EngineError, Profile
from gpu_lab.engines.transport import Reply, parse_json


def finish(p):
    """Allow a persistent adapter to release its model on EOF. Reap the owned process group."""
    with contextlib.suppress(OSError):
        p.stdin.close()
    with contextlib.suppress(subprocess.TimeoutExpired):
        p.wait(timeout=0.3)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            break
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(timeout=1)
    p.wait()
    p.stdout.close()


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise EngineError("request timed out")
    return seconds


def exchange(p, data, deadline, persistent):
    """Nonblocking pipes bound both a stalled reader and an unbounded writer."""
    if len(data) > MAX_BYTES:
        raise EngineError("request exceeds 16 MiB")
    with selectors.DefaultSelector() as poll:
        sent = total = 0
        poll.register(p.stdin, selectors.EVENT_WRITE)
        poll.register(p.stdout, selectors.EVENT_READ)
        buf = bytearray()
        # A filter can write a full pipe of output while it still needs input.
        # Read and write concurrently to avoid deadlocking on large cases.
        while True:
            events = poll.select(remaining(deadline))
            if not events:
                raise EngineError("request timed out")
            for key, _ in events:
                if key.fileobj is p.stdin:
                    sent += os.write(key.fd, data[sent : sent + 65536])
                    if sent == len(data):
                        poll.unregister(p.stdin)
                        if not persistent:
                            p.stdin.close()
                    continue
                part = os.read(key.fd, 65536)
                if not part:
                    if persistent:
                        raise EngineError("adapter exited before completing its reply")
                    if sent != len(data):
                        raise EngineError("command stopped before accepting its input")
                    if p.wait(timeout=remaining(deadline)):
                        raise EngineError(f"engine command exited {p.returncode}")
                    yield bytes(buf)
                    return
                total += len(part)
                if total > MAX_BYTES:
                    raise EngineError("response exceeds 16 MiB")
                start = len(buf)
                buf.extend(part)
                if persistent:
                    consumed = 0
                    while (end := buf.find(b"\n", start)) != -1:
                        if sent != len(data):
                            raise EngineError("adapter replied before accepting the complete request")
                        yield bytes(buf[consumed:end]), end + 1 < len(buf)
                        start = consumed = end + 1
                    if consumed:
                        del buf[:consumed]


def read_adapter(p, request, deadline):
    payload = json.dumps(request, allow_nan=False).encode() + b"\n"
    frames = ((parse_json(line), more) for line, more in exchange(p, payload, deadline, True))
    return read_events(request["id"], frames)


def read_events(index, frames):
    chunks, first = [], None
    for event, more in frames:
        if not isinstance(event, dict) or type(event.get("id")) is not int or event["id"] != index:
            raise EngineError("expected a JSON line with the current request id")
        fields = event.keys() - {"id", "output_tokens"}
        if more and fields & {"output", "done"}:
            raise EngineError("unexpected data after the adapter reply")
        if fields == {"output"} and not chunks:
            return Reply(event["output"], event.get("output_tokens"), None)
        if fields == {"delta"} and isinstance(event["delta"], str) and "output_tokens" not in event:
            if event["delta"]:
                first = first or time.monotonic()
                chunks.append(event["delta"])
        elif fields == {"done"} and event["done"] is True and chunks:
            return Reply("".join(chunks), event.get("output_tokens"), first)
        elif "error" in event:
            raise EngineError("adapter reported an error")
        else:
            raise EngineError("invalid adapter event")
    raise EngineError("missing adapter reply")


class Local:
    def __init__(self, profile: Profile):
        self.profile = profile
        self.persistent = profile.protocol in ("stdio", "python")
        self.active = set()
        self.lock = threading.Lock()
        self.closed = False

    def start(self, budget):
        with self.lock:
            if self.closed:
                raise EngineError("request cancelled")
            if self.persistent and self.active:
                return next(iter(self.active))
            cfg = self.profile.settings
            if self.profile.protocol == "python":
                argv = [
                    cfg.get("interpreter", "$python"),
                    "-Bu",
                    str(Path(__file__).with_name("python_adapter.py")),
                    str(self.profile.root / cfg["script"]),
                    cfg.get("function", "predict"),
                ]
            else:
                argv = list(cfg["command"])
            if argv[0] == "$python":
                argv[0] = sys.executable
            env = dict(os.environ, GPU_LAB_MODEL=cfg.get("model", ""), GPU_LAB_MAX_TOKENS=str(budget))
            try:
                p = subprocess.Popen(
                    argv,
                    cwd=self.profile.root,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    bufsize=0,
                    start_new_session=True,
                )
            except OSError as exc:
                raise EngineError(f"could not start engine command ({type(exc).__name__})") from None
            self.active.add(p)
            for pipe in (p.stdin, p.stdout):
                os.set_blocking(pipe.fileno(), False)
            return p

    def close(self):
        with self.lock:
            self.closed = True
            active = list(self.active)
            self.active.clear()
        # Signal every active one-shot command before waiting on any of them.
        if not self.persistent:
            for p in active:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGTERM)
        for p in active:
            finish(p)

    def request(self, index, value, budget, timeout):
        deadline = time.monotonic() + timeout
        p = self.start(budget)
        try:
            if self.persistent:
                request = {"schema": 1, "id": index, "input": value, "max_tokens": budget}
                if "model" in self.profile.settings:
                    request["model"] = self.profile.settings["model"]
                return read_adapter(p, request, deadline)
            payload = (value + "\n").encode()
            raw = next(exchange(p, payload, deadline, False))
            return Reply(raw.decode("utf-8").removesuffix("\n").removesuffix("\r"), None, None)
        except subprocess.TimeoutExpired:
            raise EngineError("request timed out") from None
        except (OSError, ValueError) as exc:
            raise EngineError(f"engine I/O failed ({type(exc).__name__})") from None
        finally:
            if not self.persistent:
                with self.lock:
                    owned = p in self.active
                    self.active.discard(p)
                if owned:
                    finish(p)
