"""CLI entrypoint: build the knowledge graph and run the core queries (Phase 2).

Usage:
    python scripts/build_graph.py

Why this exists: proves the graph builds from the generated CSVs and that the
six analytics queries work end to end. Also exports a standalone HTML graph
visualization when pyvis is available.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

from opencybergraph import config  # noqa: E402
from opencybergraph.graph import queries as Q  # noqa: E402
from opencybergraph.graph.builder import GraphBuilder, nodes_of_type  # noqa: E402


def _show(title: str, df, n: int = 8) -> None:
    print(f"\n=== {title} ===")
    if hasattr(df, "empty") and df.empty:
        print("  (no rows)")
        return
    print(df.head(n).to_string(index=False))


def main() -> None:
    config.ensure_dirs()
    g = GraphBuilder().build()
    print(
        f"Graph built: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges "
        f"({len(nodes_of_type(g, 'Service'))} services, "
        f"{len(nodes_of_type(g, 'Incident'))} incidents)."
    )

    _show("Q1 services without an owning team", Q.services_without_team(g))
    _show("Q2 highest fan-in services", Q.highest_fan_in(g, top_n=8))
    _show(
        "Q3 services >2 hops from any critical service",
        Q.services_far_from_critical(g, 2),
    )
    _show("Q4 defect density per service", Q.defect_density(g))
    _show("Q5 MTTR trend by team", Q.mttr_trend_by_team(g))

    # Q6 blast radius for the highest fan-in service.
    top = Q.highest_fan_in(g, top_n=1)
    if not top.empty:
        svc = top.iloc[0]["service_id"]
        br = Q.blast_radius(g, svc, hops=3)
        print(f"\n=== Q6 blast radius of {br.get('name')} ({svc}), 3 hops ===")
        print(f"  {br['count']} services impacted")

    # Optional HTML visualization.
    try:
        from opencybergraph.viz.graph_render import export_pyvis

        out = config.PROCESSED_DIR / "dependency_graph.html"
        path = export_pyvis(g, out)
        if path:
            print(f"\nGraph visualization written to: {path}")
    except Exception as exc:  # pragma: no cover - viz is optional
        print(f"\n(Skipped HTML viz: {exc})")


if __name__ == "__main__":
    main()
