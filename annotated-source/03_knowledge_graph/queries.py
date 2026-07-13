"""Analytics queries over the knowledge graph (Phase 2).

Why this exists: these are the questions a reliability engineer actually asks of
the org graph. They are deliberately small, named, and typed so the API and the
dashboard can expose them by name, and so the ML layer can reuse the same
topology math (fan-in, blast radius) it relies on as features.

"Blast radius" is defined as the set of services that *depend on* a service
(directly or transitively): if that service fails, those are the ones that feel
it. In a DEPENDS_ON graph (A depends on B), that is the set of ancestors of B.
"""

from __future__ import annotations

import networkx as nx
import pandas as pd

from .builder import dependency_subgraph, nodes_of_type


def services_without_team(g: nx.DiGraph) -> pd.DataFrame:
    """Q1: services that have no OWNED_BY edge to an existing Team node."""
    rows = []
    teams = set(nodes_of_type(g, "Team"))
    for svc in nodes_of_type(g, "Service"):
        owners = [
            v
            for _u, v, d in g.out_edges(svc, data=True)
            if d.get("rel") == "OWNED_BY" and v in teams
        ]
        if not owners:
            rows.append({"service_id": svc, "name": g.nodes[svc].get("name")})
    return pd.DataFrame(rows, columns=["service_id", "name"])


def highest_fan_in(g: nx.DiGraph, top_n: int = 10) -> pd.DataFrame:
    """Q2: services with the most direct dependents (incoming DEPENDS_ON)."""
    dep = dependency_subgraph(g)
    rows = [
        {
            "service_id": s,
            "name": g.nodes[s].get("name"),
            "criticality": g.nodes[s].get("criticality"),
            "fan_in": dep.in_degree(s),
        }
        for s in dep.nodes
    ]
    df = pd.DataFrame(rows)
    return df.sort_values("fan_in", ascending=False).head(top_n).reset_index(drop=True)


def services_far_from_critical(g: nx.DiGraph, n_hops: int = 2) -> pd.DataFrame:
    """Q3: services more than ``n_hops`` from any 'critical' service.

    Distance is measured on the undirected dependency topology (failure can
    propagate either way through the chain when reasoning about reach).
    """
    dep = dependency_subgraph(g).to_undirected()
    critical = [
        s for s in dep.nodes if g.nodes[s].get("criticality") == "critical"
    ]
    rows = []
    for s in dep.nodes:
        if g.nodes[s].get("criticality") == "critical":
            continue
        nearest = min(
            (
                nx.shortest_path_length(dep, s, c)
                for c in critical
                if nx.has_path(dep, s, c)
            ),
            default=None,
        )
        if nearest is None or nearest > n_hops:
            rows.append(
                {
                    "service_id": s,
                    "name": g.nodes[s].get("name"),
                    "hops_to_critical": nearest if nearest is not None else -1,
                }
            )
    return pd.DataFrame(rows, columns=["service_id", "name", "hops_to_critical"])


def defect_density(g: nx.DiGraph) -> pd.DataFrame:
    """Q4: number of defects AFFECTS-ing each service, highest first."""
    counts: dict[str, int] = {s: 0 for s in nodes_of_type(g, "Service")}
    for u, v, d in g.edges(data=True):
        if d.get("rel") == "AFFECTS" and v in counts:
            counts[v] += 1
    rows = [
        {
            "service_id": s,
            "name": g.nodes[s].get("name"),
            "defect_count": c,
        }
        for s, c in counts.items()
    ]
    df = pd.DataFrame(rows)
    return df.sort_values("defect_count", ascending=False).reset_index(drop=True)


def mttr_trend_by_team(g: nx.DiGraph) -> pd.DataFrame:
    """Q5: mean incident MTTR (minutes) and incident count per owning team."""
    # Map service -> team
    svc_team = {}
    for svc in nodes_of_type(g, "Service"):
        for _u, v, d in g.out_edges(svc, data=True):
            if d.get("rel") == "OWNED_BY":
                svc_team[svc] = v
    agg: dict[str, list[float]] = {}
    for inc in nodes_of_type(g, "Incident"):
        svc = g.nodes[inc].get("service_id")
        team = svc_team.get(svc)
        if team is None:
            continue
        mttr = g.nodes[inc].get("mttr_minutes")
        if mttr is None:
            continue
        agg.setdefault(team, []).append(float(mttr))
    rows = [
        {
            "team_id": team,
            "name": g.nodes[team].get("name"),
            "incident_count": len(vals),
            "avg_mttr_minutes": round(sum(vals) / len(vals), 1),
        }
        for team, vals in agg.items()
    ]
    df = pd.DataFrame(
        rows, columns=["team_id", "name", "incident_count", "avg_mttr_minutes"]
    )
    if df.empty:
        return df
    return df.sort_values("avg_mttr_minutes", ascending=False).reset_index(drop=True)


def blast_radius(g: nx.DiGraph, service_id: str, hops: int = 3) -> dict:
    """Q6: services impacted if ``service_id`` fails, within ``hops`` hops.

    These are the dependents (ancestors in DEPENDS_ON) reachable within N hops.
    """
    dep = dependency_subgraph(g)
    if service_id not in dep:
        return {"service_id": service_id, "hops": hops, "impacted": [], "count": 0}
    reversed_dep = dep.reverse(copy=False)
    reached = nx.single_source_shortest_path_length(
        reversed_dep, service_id, cutoff=hops
    )
    impacted = [
        {"service_id": n, "name": g.nodes[n].get("name"), "hops": dist}
        for n, dist in reached.items()
        if n != service_id
    ]
    impacted.sort(key=lambda r: (r["hops"], r["service_id"]))
    return {
        "service_id": service_id,
        "name": g.nodes[service_id].get("name"),
        "hops": hops,
        "impacted": impacted,
        "count": len(impacted),
    }


def blast_radius_size(g: nx.DiGraph, hops: int = 3) -> dict[str, int]:
    """Helper: blast-radius size for every service (used by ML + dashboard)."""
    dep = dependency_subgraph(g)
    reversed_dep = dep.reverse(copy=False)
    sizes: dict[str, int] = {}
    for s in dep.nodes:
        reached = nx.single_source_shortest_path_length(
            reversed_dep, s, cutoff=hops
        )
        sizes[s] = len(reached) - 1  # exclude self
    return sizes


# Registry so the API/dashboard can run a query by name.
NAMED_QUERIES = {
    "services_without_team": services_without_team,
    "highest_fan_in": highest_fan_in,
    "services_far_from_critical": services_far_from_critical,
    "defect_density": defect_density,
    "mttr_trend_by_team": mttr_trend_by_team,
}
