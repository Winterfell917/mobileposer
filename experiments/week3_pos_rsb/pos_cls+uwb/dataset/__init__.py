"""Compatibility re-export for the migrated position data package."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobileposer_research.position.data import *  # noqa: F401,F403,E402
