#!/usr/bin/env python3
"""checked_run.py -- run one of radiance's own measurement scripts unchanged and fail unless the server answered
every request it made.

    checked_run.py COMMAND...      e.g. checked_run.py sh "$RADIANCE_SRC/scripts/ident.sh" (the environment passes on)

WHY. The scripts never look at what the server answers. scripts/ident.sh hashes `.choices[0].message.content` of
each reply: a server that answers 404 -- radiance 2.x does, for a model id its configuration does not name, and
ident.sh asks for "m" -- gives `null` six times, six identical hashes, and an identity check PASSES on no output at
all. scripts/cstep2.sh throws its replies away (-o /dev/null) and asks for "q".

HOW. COMMAND runs with a `curl` shim first on PATH (written to a temporary directory here; nothing of the release's
is touched). A curl to a /v1/ URL goes through the real curl with its response headers, body and exit code recorded;
anything else (/metrics, /health) runs the real curl untouched. Afterwards every recorded request must have answered
HTTP 200, and a body that was kept (not sent to -o) must be JSON whose first choice carries non-empty content
(message.content or text). No recorded request at all fails too: the script asked the server nothing.

COMMAND's own output passes through as it is; one line starting "gpu-lab:" is appended. Exit: COMMAND's code when it
failed, else 3 when an answer failed the check, else 0. A SIGTERM (the harness's step timeout) goes to COMMAND's
whole process group. Python standard library only.
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

SHIM = r"""#!/bin/sh
# curl as checked_run.py sees it: a request to a /v1/ URL is recorded (its arguments, response headers, body, exit)
case "$*" in *"/v1/"*) ;; *) exec "$GPU_LAB_REAL_CURL" "$@" ;; esac
r=$(mktemp "$GPU_LAB_CALLS/call.XXXXXX") || exit 99
printf '%s\n' "$@" > "$r.args"
{ "$GPU_LAB_REAL_CURL" -D "$r.head" "$@"; echo $? > "$r.rc"; } | tee "$r.body"
exit "$(cat "$r.rc")"
"""


def read(path):
    try:
        return Path(path).read_text(errors="replace")
    except FileNotFoundError:
        return ""


def content(body):
    """The first choice's text of a completion reply, or None."""
    try:
        choice = (json.loads(body).get("choices") or [None])[0] or {}
    except (ValueError, AttributeError, TypeError):
        return None
    text = (choice.get("message") or {}).get("content") if isinstance(choice, dict) else None
    if text is None and isinstance(choice, dict):
        text = choice.get("text")
    return text if isinstance(text, str) else None


def check(calls):
    """(number of requests, [what was wrong with each bad one]) from the shim's records in `calls`."""
    bad, n = [], 0
    for args_file in sorted(Path(calls).glob("*.args")):
        base = str(args_file)[:-len(".args")]
        n += 1
        args = args_file.read_text().splitlines()
        url = next((a for a in args if "/v1/" in a), "?")
        codes = re.findall(r"^HTTP/\S+ (\d{3})", read(base + ".head"), re.M)
        body = read(base + ".body")
        if not codes or codes[-1] != "200":
            bad.append(f"{url} answered {codes[-1] if codes else 'nothing'} (curl exit {read(base + '.rc').strip()})"
                       + (f": {body.strip()[:200]}" if body.strip() else ""))
        elif "-o" not in args and not (content(body) or "").strip():
            bad.append(f"{url} answered 200 with no content: {body.strip()[:200] or 'an empty body'}")
    if n == 0:
        bad.append("the command made no request to a /v1/ URL")
    return n, bad


def main(argv):
    if not argv:
        print("usage: checked_run.py COMMAND...", file=sys.stderr)
        return 2
    real = shutil.which("curl")
    if not real:
        print("checked_run: curl is not on PATH", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="checked-run-") as tmp:
        shim_dir, calls = Path(tmp, "bin"), Path(tmp, "calls")
        shim_dir.mkdir()
        calls.mkdir()
        (shim_dir / "curl").write_text(SHIM)
        (shim_dir / "curl").chmod(0o755)
        env = dict(os.environ, PATH=f"{shim_dir}{os.pathsep}{os.environ.get('PATH', '')}",
                   GPU_LAB_REAL_CURL=real, GPU_LAB_CALLS=str(calls))
        child = subprocess.Popen(argv, env=env, start_new_session=True)

        def forward(sig, _frame):
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                pass
            sys.exit(128 + sig)

        signal.signal(signal.SIGTERM, forward)
        signal.signal(signal.SIGINT, forward)
        rc = child.wait()
        n, bad = check(calls)
    sys.stdout.flush()
    if bad:
        print(f"gpu-lab: FAILED: {len(bad)} of {n} request(s) to the server not answered properly: " + " | ".join(bad[:4]))
    else:
        print(f"gpu-lab: all {n} request(s) to the server answered 200 (every reply kept had content)")
    if rc != 0:
        return rc
    return 3 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
