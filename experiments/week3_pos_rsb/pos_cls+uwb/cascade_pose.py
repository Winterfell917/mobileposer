"""Compatibility imports for the historical cascade module."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobileposer_research.position.cascade_pose import *  # noqa: F401,F403,E402
