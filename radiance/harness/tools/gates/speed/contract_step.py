"""Run the serving contract with literal arguments and retain its native verdict."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path


def main(out: Path, url: str) -> int:
    try:
        # Keep the existing SPEED_CONTRACT_ARGS interface. The adapter quotes
        # each word, so paths and wildcards survive without shell evaluation.
        extra = shlex.split(os.environ.get("SPEED_CONTRACT_ARGS", ""))
        command = [
            os.environ["SPEED_CONTRACT_BIN"],
            "run",
            "--url",
            url,
            "--model",
            os.environ.get("SPEED_CONTRACT_MODEL") or "m",
            "--contract",
            os.environ["SPEED_CONTRACT"],
            "--out",
            str(out),
            *extra,
        ]
        out.mkdir(parents=True, exist_ok=True)
        rc = subprocess.run(command, check=False).returncode
        (out / "rc").write_text(f"{rc}\n", encoding="ascii")
    except (KeyError, OSError, ValueError) as exc:
        print(f"Cannot run serving contract: {exc}", file=sys.stderr)
        return 2
    # A valid measurement can be a failure or incomplete. The parent merges
    # those verdicts. Only execution errors invalidate the entire speed pass.
    return 0 if rc in (0, 1, 3) else rc if rc > 0 else 128 - rc


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), sys.argv[2]))
