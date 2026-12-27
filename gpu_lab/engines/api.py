"""Run GPU Lab cases against an already-loaded inference function."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from copy import deepcopy
from pathlib import Path
from typing import Any

from gpu_lab.engines.local import read_events
from gpu_lab.engines.profile import (
    MAX_BYTES,
    EngineError,
    Profile,
    load_cases,
    read_file,
    text,
    validate_run,
)
from gpu_lab.engines.python_adapter import events
from gpu_lab.engines.runner import Job, run
from gpu_lab.engines.transport import parse_json


class _Callback:
    def __init__(self, predict, model):
        self.predict = predict
        self.model = model

    def request(self, index, value, budget, timeout):
        request = {"schema": 1, "id": index, "input": deepcopy(value), "max_tokens": budget}
        if self.model is not None:
            request["model"] = self.model

        def frames():
            length = 0
            for event in events(self.predict, request):
                try:
                    raw = json.dumps(event, allow_nan=False, ensure_ascii=False).encode()
                except (TypeError, ValueError, OverflowError, RecursionError):
                    raise EngineError("callback output must be finite JSON") from None
                length += len(raw)
                if length > MAX_BYTES:
                    raise EngineError("response exceeds 16 MiB")
                yield parse_json(raw), False

        return read_events(index, frames())

    def close(self):
        # The application owns its model and runtime.
        pass


def evaluate(
    predict: Callable[[dict], Any],
    cases: Iterable[dict] | str | Path,
    *,
    model: str | None = None,
    max_tokens: int = 64,
    repeat: int = 1,
    warmup: int = 0,
) -> dict:
    """Evaluate a synchronous function, on the calling thread, without writing files.

    Pass a JSON Lines path or an iterable of case dictionaries. The function
    takes a request dictionary and returns a JSON value, an (output, token_count)
    pair, or an iterator of text chunks. The application owns synchronization,
    timeouts and device placement. The returned record contains no case text.
    """
    if not callable(predict):
        raise TypeError("predict must be callable")
    if model is not None and not text(model):
        raise ValueError("expected a model name")
    if any(type(value) is not int for value in (repeat, warmup, max_tokens)):
        raise TypeError("repeat, warmup and max_tokens must be integers")
    if isinstance(cases, (str, Path)):
        raw = read_file(Path(cases))
    else:
        buffer = bytearray()
        for case in cases:
            buffer.extend(json.dumps(case, allow_nan=False, ensure_ascii=False).encode())
            buffer.extend(b"\n")
            if len(buffer) > MAX_BYTES:
                raise ValueError("cases must fit in 16 MiB")
        raw = bytes(buffer)
    profile = Profile("callback", {}, Path("."), "")
    records = load_cases(raw, profile.protocol)
    options = {"warmup": warmup, "repeat": repeat, "max_tokens": max_tokens, "concurrency": 1}
    validate_run(profile, records, **options)
    job = Job(profile, records, hashlib.sha256(raw).hexdigest(), {**options, "timeout": None})
    return run(job, client=_Callback(predict, model))
