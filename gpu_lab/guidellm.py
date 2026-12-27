#!/usr/bin/env python3
"""Run GuideLLM with an explicit model, endpoint and output directory."""
from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import yaml


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="gpu-lab benchmark", description=__doc__)
    parser.add_argument("--config", type=Path, help="Optional YAML with model, endpoint, output_dir and args")
    parser.add_argument("--target-url", "--endpoint", dest="endpoint")
    parser.add_argument("--model")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--guidellm", default="guidellm", help="Executable from PATH or explicit path")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = {}
    if args.config:
        try:
            config = yaml.safe_load(args.config.read_text()) or {}
        except (OSError, yaml.YAMLError) as exc:
            parser.error(str(exc))
        if not isinstance(config, dict):
            parser.error("config must be a mapping")
    values = {key: getattr(args, key) or config.get(key) for key in ("model", "endpoint", "output_dir")}
    for key, value in values.items():
        if not value or not isinstance(value, (str, Path)):
            parser.error(f"{key} is required as an argument or config key")
    extra = config.get("args", [])
    if not isinstance(extra, list) or any(not isinstance(arg, str) for arg in extra):
        parser.error("config args must be a list of strings")
    cmd = [args.guidellm, "benchmark", *extra, "--target", str(values["endpoint"]),
           "--model", str(values["model"]), "--output-path", str(values["output_dir"])]
    if args.dry_run:
        print(shlex.join(cmd))
        return 0
    if not shutil.which(args.guidellm):
        parser.error(f"GuideLLM executable not found: {args.guidellm}")
    Path(values["output_dir"]).mkdir(parents=True, exist_ok=True)
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
