"""Build the knowledge graph from the synthetic CSVs (Phase 2).

Why this exists: every downstream layer (queries, ML features, API) needs a
single, authoritative in-memory representation of the org. ``GraphBuilder``
turns the flat CSVs into a typed ``networkx.DiGraph`` that matches the schema in
docs/ARCHITECTURE.md exactly: each node carries a ``type`` plus its properties,
and each edge carries a ``rel`` naming the relationship.

NetworkX is the default backend (zero setup). A Neo4j backend can be added
behind the same builder interface later without touching callers.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd

from ..config import CSV_FILES, SYNTHETIC_DIR


def _load_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for name, fname in CSV_FILES.items():
        path = data_dir / fname
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run scripts/generate_dataset.py first."
            )
        tables[name] = pd.read_csv(path)
    return tables


class GraphBuilder:
    """Load the synthetic dataset into a directed knowledge graph."""

    def __init__(self, data_dir: str | Path = SYNTHETIC_DIR) -> None:
        self.data_dir = Path(data_dir)

    def build(self) -> nx.DiGraph:
        """Build from CSVs on disk."""
        return self.build_from_tables(_load_tables(self.data_dir))

    def build_from_tables(self, tables: dict[str, pd.DataFrame]) -> nx.DiGraph:
        """Build directly from in-memory tables (used by tests + pipelines)."""
        g = nx.DiGraph()

        for _, t in tables["teams"].iterrows():
            g.add_node(t["id"], type="Team", **t.to_dict())

        for _, s in tables["services"].iterrows():
            g.add_node(s["id"], type="Service", **s.to_dict())
            g.add_edge(s["id"], s["team_id"], rel="OWNED_BY")

        for _, d in tables["dependencies"].iterrows():
            # Service --DEPENDS_ON--> Service
            g.add_edge(d["src_service_id"], d["dst_service_id"], rel="DEPENDS_ON")

        for _, r in tables["releases"].iterrows():
            g.add_node(r["id"], type="Release", **r.to_dict())
            g.add_edge(r["service_id"], r["id"], rel="HAS_RELEASE")

        for _, s in tables["stories"].iterrows():
            # Story has its own "type" column (feature/bug/tech-debt); keep it
            # as "story_type" so it does not clash with the node-kind attribute.
            attrs = s.to_dict()
            attrs["story_type"] = attrs.pop("type")
            g.add_node(s["id"], type="Story", **attrs)
            g.add_edge(s["id"], s["release_id"], rel="IMPLEMENTED_IN")

        for _, d in tables["defects"].iterrows():
            g.add_node(d["id"], type="Defect", **d.to_dict())
            g.add_edge(d["id"], d["release_id"], rel="FOUND_IN")
            g.add_edge(d["id"], d["service_id"], rel="AFFECTS")

        for _, i in tables["incidents"].iterrows():
            g.add_node(i["id"], type="Incident", **i.to_dict())
            g.add_edge(i["id"], i["release_id"], rel="OCCURRED_IN")
            g.add_edge(i["id"], i["service_id"], rel="IMPACTS")
            caused = i.get("caused_by_defect_id")
            if isinstance(caused, str) and caused:
                g.add_edge(i["id"], caused, rel="CAUSED_BY")

        return g


def nodes_of_type(g: nx.DiGraph, node_type: str) -> list[str]:
    """Return all node ids of a given ``type``."""
    return [n for n, d in g.nodes(data=True) if d.get("type") == node_type]


def dependency_subgraph(g: nx.DiGraph) -> nx.DiGraph:
    """Return the Service-only subgraph of DEPENDS_ON edges.

    Used for centrality and blast-radius math, where only the service-to-service
    dependency topology matters.
    """
    services = set(nodes_of_type(g, "Service"))
    dep = nx.DiGraph()
    dep.add_nodes_from((s, g.nodes[s]) for s in services)
    for u, v, d in g.edges(data=True):
        if d.get("rel") == "DEPENDS_ON" and u in services and v in services:
            dep.add_edge(u, v)
    return dep
