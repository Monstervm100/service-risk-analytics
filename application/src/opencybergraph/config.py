"""Central configuration: filesystem paths, seeds, and backend flags.

Why this exists: every layer (data generation, graph, ML, API) needs to agree
on *where* data lives and *which* random seed produced it. Keeping that in one
module avoids hard-coded paths drifting apart across the codebase.
"""

from __future__ import annotations

import os
from pathlib import Path

# Repository root = three parents up from this file
# (src/opencybergraph/config.py -> src/opencybergraph -> src -> repo root).
PACKAGE_DIR: Path = Path(__file__).resolve().parent
SRC_DIR: Path = PACKAGE_DIR.parent
REPO_ROOT: Path = SRC_DIR.parent

DATA_DIR: Path = REPO_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
SYNTHETIC_DIR: Path = DATA_DIR / "synthetic"
PROCESSED_DIR: Path = DATA_DIR / "processed"

MODELS_DIR: Path = PACKAGE_DIR / "ml" / "models"
STATIC_DIR: Path = PACKAGE_DIR / "api" / "static"

DEFAULT_SEED: int = 42

# "networkx" (default, zero setup) or "neo4j" (optional scale demo).
GRAPH_BACKEND: str = os.environ.get("OCG_GRAPH_BACKEND", "networkx")

# Incident is attributed to a release if detected within this window of deploy.
INCIDENT_WINDOW_DAYS: int = 14

# Canonical CSV filenames written by the generator and read by the graph layer.
CSV_FILES: dict[str, str] = {
    "teams": "teams.csv",
    "services": "services.csv",
    "dependencies": "dependencies.csv",
    "releases": "releases.csv",
    "stories": "stories.csv",
    "defects": "defects.csv",
    "incidents": "incidents.csv",
}


def ensure_dirs() -> None:
    """Create the data/model directories if they do not yet exist."""
    for path in (RAW_DIR, SYNTHETIC_DIR, PROCESSED_DIR, MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)
