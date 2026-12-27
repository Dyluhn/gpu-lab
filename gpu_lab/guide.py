"""Find instructions for agents without cloning the repository or loading a model."""

from __future__ import annotations

import argparse
import json
import re

from gpu_lab.paths import ROOT


def sections():
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    chapters = re.split(r"(?m)^## ", text)
    result = {"overview": chapters[0].strip()}
    for chapter in chapters[1:]:
        name = chapter.splitlines()[0].split()[0].lower()
        result[name] = "## " + chapter.strip()
    result["performance"] = (ROOT / "docs/PERFORMANCE.md").read_text(encoding="utf-8").strip()
    return result


def main(argv=None):
    topics = sections()
    p = argparse.ArgumentParser(prog="gpu-lab guide", description=__doc__, allow_abbrev=False)
    p.add_argument("topic", choices=tuple(topics), nargs="?", help="omit for the agent handbook")
    p.add_argument("--list", action="store_true", help="print the topic index")
    p.add_argument("--json", action="store_true", help="return a JSON object with Markdown sections")
    args = p.parse_args(argv)
    if args.list:
        view = {name: body.splitlines()[0].lstrip("# ") for name, body in topics.items()}
    elif args.topic:
        view = {args.topic: topics[args.topic]}
    else:
        view = {k: v for k, v in topics.items() if k != "performance"}
    if args.json:
        print(json.dumps({"schema": 1, "sections": view}))
    elif args.list:
        print("\n".join(f"{key:16} {name}" for key, name in view.items()))
    else:
        print("\n\n".join(view.values()))
    return 0
