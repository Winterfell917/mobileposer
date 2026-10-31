#!/usr/bin/env python3
"""Compatibility entry point for recorded-data evaluation."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobileposer_research.position.evaluate_real import *  # noqa: F401,F403,E402
from mobileposer_research.position.evaluate_real import main

if __name__ == "__main__":
    main()
