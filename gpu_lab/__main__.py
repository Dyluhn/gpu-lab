"""Support both python -m gpu_lab and the checkout launcher."""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpu_lab.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
