"""Stand-alone SDK bridge. Needs only the standard library in the engine's Python."""

import json
import os
import runpy
import sys
from collections.abc import Iterator
from pathlib import Path


def events(predict, request):
    """Normalize a return value, a value/count pair or streamed text."""
    index = request["id"]
    try:
        output = predict(request)
        if isinstance(output, Iterator):
            while True:
                try:
                    yield {"id": index, "delta": next(output)}
                except StopIteration as end:
                    yield {"id": index, "done": True, "output_tokens": end.value}
                    return
        elif isinstance(output, tuple) and len(output) == 2:
            yield {"id": index, "output": output[0], "output_tokens": output[1]}
        else:
            yield {"id": index, "output": output}
    except Exception:  # noqa: BLE001 - do not disclose SDK failures or inputs
        yield {"id": index, "error": True}


def serve(predict, source, channel):
    for line in source:
        request = json.loads(line)
        for event in events(predict, request):
            try:
                serialized = json.dumps(event, allow_nan=False)
            except (TypeError, ValueError, OverflowError, RecursionError):
                serialized = json.dumps({"id": request["id"], "error": True})
            print(serialized, file=channel, flush=True)
            if "error" in event:
                return


def main():
    # SDKs and native extensions often log to stdout while loading. Keep their
    # output separate from the protocol, even when they write to descriptor 1.
    channel = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    script, function = Path(sys.argv[1]), sys.argv[2]
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script)]
    predict = runpy.run_path(str(script))[function]
    serve(predict, sys.stdin, channel)


if __name__ == "__main__":
    main()
