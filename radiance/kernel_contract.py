#!/usr/bin/env python3
"""Compatibility launcher for the standalone Radiance kernel checker."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_lab.radiance.kernel_contract import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
