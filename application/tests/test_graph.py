"""Tests for the graph builder and queries (Phase 2)."""

from __future__ import annotations

import pandas as pd

from opencybergraph.graph import queries as Q
from opencybergraph.graph.builder import GraphBuilder, nodes_of_type


def _crafted_graph():
    """Tiny, fully-known graph so query results are deterministic.

    Dependencies (src depends on dst): B->A, C->B, D->A.
    So A has fan-in 2 (B, D) and blast radius {B, D, C}.
    """
    teams = pd.DataFrame(
        [{"id": "team-000", "name": "Falcon Squad", "size": 5, "region": "NA-East"}]
    )
    services = pd.DataFrame(
        [
            {"id": "svc-A", "name": "auth-core", "criticality": "critical",
             "tech_stack": "Go", "team_id": "team-000"},
            {"id": "svc-B", "name": "billing-api", "criticality": "high",
             "tech_stack": "Go", "team_id": "team-000"},
            {"id": "svc-C", "name": "search-hub", "criticality": "low",
             "tech_stack": "Go", "team_id": "team-000"},
            {"id": "svc-D", "name": "notify-worker", "criticality": "low",
             "tech_stack": "Go", "team_id": "team-000"},
        ]
    )
    dependencies = pd.DataFrame(
        [
            {"src_service_id": "svc-B", "dst_service_id": "svc-A"},
            {"src_service_id": "svc-C", "dst_service_id": "svc-B"},
            {"src_service_id": "svc-D", "dst_service_id": "svc-A"},
        ]
    )
    releases = pd.DataFrame(
        [
            {"id": "svc-A-r00", "service_id": "svc-A", "version": "1.0.0",
             "release_date": "2025-01-01", "lines_changed": 100},
            {"id": "svc-B-r00", "service_id": "svc-B", "version": "1.0.0",
             "release_date": "2025-01-02", "lines_changed": 100},
        ]
    )
    stories = pd.DataFrame(
        [{"id": "story-0", "title": "x", "type": "feature", "points": 3,
          "team_id": "team-000", "sprint": "S01", "release_id": "svc-A-r00"}]
    )
    defects = pd.DataFrame(
        [
            {"id": "def-0", "severity": "high", "service_id": "svc-B",
             "release_id": "svc-B-r00", "created_date": "2025-01-03",
             "resolved_date": None},
            {"id": "def-1", "severity": "low", "service_id": "svc-B",
             "release_id": "svc-B-r00", "created_date": "2025-01-04",
             "resolved_date": None},
        ]
    )
    incidents = pd.DataFrame(
        columns=[
            "id", "severity", "service_id", "release_id", "detected_at",
            "resolved_at", "mttr_minutes", "caused_by_defect_id",
        ]
    )
    tables = {
        "teams": teams, "services": services, "dependencies": dependencies,
        "releases": releases, "stories": stories, "defects": defects,
        "incidents": incidents,
    }
    return GraphBuilder().build_from_tables(tables)


def test_node_types_present():
    g = _crafted_graph()
    assert set(nodes_of_type(g, "Service")) == {"svc-A", "svc-B", "svc-C", "svc-D"}
    assert nodes_of_type(g, "Team") == ["team-000"]


def test_highest_fan_in():
    g = _crafted_graph()
    top = Q.highest_fan_in(g, top_n=1)
    assert top.iloc[0]["service_id"] == "svc-A"
    assert top.iloc[0]["fan_in"] == 2


def test_blast_radius():
    g = _crafted_graph()
    br = Q.blast_radius(g, "svc-A", hops=3)
    impacted = {i["service_id"] for i in br["impacted"]}
    assert impacted == {"svc-B", "svc-C", "svc-D"}
    assert br["count"] == 3


def test_defect_density():
    g = _crafted_graph()
    dd = Q.defect_density(g)
    top = dd.iloc[0]
    assert top["service_id"] == "svc-B"
    assert top["defect_count"] == 2


def test_services_without_team_empty():
    g = _crafted_graph()
    assert Q.services_without_team(g).empty


def test_builder_counts_match_dataset(small_graph):
    services = nodes_of_type(small_graph, "Service")
    assert len(services) == 25
    assert small_graph.number_of_edges() > 0
