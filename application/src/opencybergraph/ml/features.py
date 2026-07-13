"""Feature engineering: turn the graph + tables into a model matrix (Phase 3).

Why this exists: the central research claim is that *graph-derived* features
(fan-in, blast radius, centrality) improve incident prediction over a plain
tabular baseline. To test that honestly the feature columns are split into two
named groups, ``GRAPH_FEATURES`` and ``TABULAR_FEATURES``, so the ablation in
``evaluate.py`` can train with and without the graph group on identical data.

Each row is one Release. The target is whether that release led to an incident
within the attribution window (see config.INCIDENT_WINDOW_DAYS).
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from ..graph.builder import dependency_subgraph, nodes_of_type
from ..graph.queries import blast_radius_size

_CRIT_NUM = {"low": 0.0, "medium": 1.0, "high": 2.0, "critical": 3.0}

GRAPH_FEATURES = [
    "fan_in",
    "fan_out",
    "betweenness",
    "pagerank",
    "blast_radius",
]
TABULAR_FEATURES = [
    "criticality_num",
    "lines_changed",
    "defect_count",
    "team_velocity",
    "prior_releases",
    "days_since_last_incident",
]
ALL_FEATURES = GRAPH_FEATURES + TABULAR_FEATURES
TARGET = "incident_within_14d"


def build_feature_matrix(g: nx.DiGraph) -> pd.DataFrame:
    """Return one row per Release with features + target + metadata columns."""
    dep = dependency_subgraph(g)
    betweenness = nx.betweenness_centrality(dep) if dep.number_of_nodes() else {}
    pagerank = nx.pagerank(dep) if dep.number_of_edges() else {n: 0.0 for n in dep}
    blast = blast_radius_size(g, hops=3)

    # Per-service team and per-team velocity (sum of story points).
    svc_team: dict[str, str] = {}
    for svc in nodes_of_type(g, "Service"):
        for _u, v, d in g.out_edges(svc, data=True):
            if d.get("rel") == "OWNED_BY":
                svc_team[svc] = v
    team_points: dict[str, float] = {}
    for story in nodes_of_type(g, "Story"):
        team = g.nodes[story].get("team_id")
        pts = float(g.nodes[story].get("points", 0) or 0)
        team_points[team] = team_points.get(team, 0.0) + pts

    # Defects per release.
    defects_per_rel: dict[str, int] = {}
    for _u, v, d in g.edges(data=True):
        if d.get("rel") == "FOUND_IN":
            defects_per_rel[v] = defects_per_rel.get(v, 0) + 1

    # Releases per service, sorted by date (for prior counts + recency).
    releases_by_svc: dict[str, list[tuple[str, pd.Timestamp]]] = {}
    for rid in nodes_of_type(g, "Release"):
        svc = g.nodes[rid].get("service_id")
        rdate = pd.to_datetime(g.nodes[rid].get("release_date"))
        releases_by_svc.setdefault(svc, []).append((rid, rdate))
    for svc in releases_by_svc:
        releases_by_svc[svc].sort(key=lambda t: t[1])

    # Incident dates per service + set of releases that had an incident (target).
    incident_dates: dict[str, list[pd.Timestamp]] = {}
    rel_has_incident: set[str] = set()
    for inc in nodes_of_type(g, "Incident"):
        svc = g.nodes[inc].get("service_id")
        rid = g.nodes[inc].get("release_id")
        rel_has_incident.add(rid)
        incident_dates.setdefault(svc, []).append(
            pd.to_datetime(g.nodes[inc].get("detected_at"))
        )

    rows = []
    for svc, rels in releases_by_svc.items():
        crit = _CRIT_NUM.get(g.nodes[svc].get("criticality"), 0.0)
        team = svc_team.get(svc)
        velocity = team_points.get(team, 0.0)
        svc_incidents = sorted(incident_dates.get(svc, []))
        for prior_count, (rid, rdate) in enumerate(rels):
            # Days since the most recent incident strictly before this release.
            past = [d for d in svc_incidents if d < rdate]
            days_since = float((rdate - max(past)).days) if past else 9999.0
            rows.append(
                {
                    "release_id": rid,
                    "service_id": svc,
                    "service_name": g.nodes[svc].get("name"),
                    "release_date": rdate,
                    "fan_in": float(dep.in_degree(svc)),
                    "fan_out": float(dep.out_degree(svc)),
                    "betweenness": float(betweenness.get(svc, 0.0)),
                    "pagerank": float(pagerank.get(svc, 0.0)),
                    "blast_radius": float(blast.get(svc, 0)),
                    "criticality_num": crit,
                    "lines_changed": float(g.nodes[rid].get("lines_changed", 0)),
                    "defect_count": float(defects_per_rel.get(rid, 0)),
                    "team_velocity": velocity,
                    "prior_releases": float(prior_count),
                    "days_since_last_incident": days_since,
                    TARGET: int(rid in rel_has_incident),
                }
            )

    df = pd.DataFrame(rows)
    return df.sort_values("release_date").reset_index(drop=True)


def time_split(
    df: pd.DataFrame, test_frac: float = 0.25
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological train/test split (no future leakage).

    Earliest ``1 - test_frac`` of releases by date become train; the most recent
    ``test_frac`` become test. This mimics predicting future releases.
    """
    df = df.sort_values("release_date").reset_index(drop=True)
    cut = int(len(df) * (1 - test_frac))
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def feature_columns(use_graph: bool = True) -> list[str]:
    """Return the feature column list, optionally excluding graph features."""
    return ALL_FEATURES if use_graph else list(TABULAR_FEATURES)


def matrix(
    df: pd.DataFrame, use_graph: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (X, y) numpy arrays for the chosen feature group."""
    cols = feature_columns(use_graph)
    return df[cols].to_numpy(dtype=float), df[TARGET].to_numpy(dtype=int)
