#!/usr/bin/env python3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobileposer_research.position.analysis.plot_training_curves import main

if __name__ == "__main__":
    main()
