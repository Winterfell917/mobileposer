#!/usr/bin/env python3
"""Compatibility entry point; use ``python -m mobileposer_research.position.train``."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobileposer_research.position.train import main

if __name__ == "__main__":
    os.environ["MOBILEPOSER_LEGACY_AUTO_RESUME"] = "1"
    main()
