#!/usr/bin/env python3
"""Kallen launcher. The program is the `kallen` package; see `python3 -m kallen --help`.

Kept so that `python3 kallen.py ...` keeps working, including the pre-0.2 form
`kallen.py --reference ... --dyson ... --output ...`, which runs the Dyson route.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kallen.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
