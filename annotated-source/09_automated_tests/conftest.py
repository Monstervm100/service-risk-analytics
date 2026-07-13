"""Shared pytest fixtures.

Why this exists: the graph, ML, and API tests all need a generated dataset on
disk. This builds one once per session (deterministically, seed 42) into the
standard synthetic dir, and exposes an in-memory graph fixture built from a
small generator so tests stay fast and isolated.
"""

from __future__ import annotations

import pytest

from opencybergraph import config
from opencybergraph.data_generation.generator import DatasetGenerator
from opencybergraph.graph.builder import GraphBuilder


@pytest.fixture(scope="session")
def synthetic_dataset():
    """Ensure a dataset exists in the standard synthetic dir; return paths."""
    config.ensure_dirs()
    teams = config.SYNTHETIC_DIR / config.CSV_FILES["teams"]
    if not teams.exists():
        DatasetGenerator(seed=42).to_csv(config.SYNTHETIC_DIR)
    return config.SYNTHETIC_DIR


@pytest.fixture(scope="session")
def small_graph():
    """A small, fast graph built directly from in-memory tables."""
    gen = DatasetGenerator(
        seed=7, n_teams=4, n_services=25, n_stories=80, n_defects=40
    )
    tables = gen.generate_all()
    return GraphBuilder().build_from_tables(tables)
