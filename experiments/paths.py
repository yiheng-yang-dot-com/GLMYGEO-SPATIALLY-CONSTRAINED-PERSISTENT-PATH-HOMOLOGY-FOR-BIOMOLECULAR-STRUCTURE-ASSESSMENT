"""Locations used by the experiment scripts.

CSW_DATA  directory with the downloaded public data (see data/README.md)
CSW_WORK  directory for intermediate files and results (created on demand)
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("CSW_DATA", REPO / "public_data"))
WORK = Path(os.environ.get("CSW_WORK", REPO / "work"))
