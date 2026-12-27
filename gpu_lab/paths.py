"""Resolve bundled assets in a checkout or installed wheel, independently of cwd."""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
# In a wheel, the HIP files, presets and private launchers live inside gpu_lab/.
# In a checkout they retain their original, user-facing repository paths.
ROOT = PACKAGE if (PACKAGE / "bin/gpu-lab").is_file() else PACKAGE.parent
