"""Optional standalone HTML export of the dependency graph (Phase 2/4).

Why this exists: the roadmap asks for a quick, shareable HTML visualization of
the dependency graph color-coded by criticality. This uses pyvis when present
and degrades gracefully (returns None) when it is not installed, so it never
blocks the core pipeline. The primary, richer visualization is the FastAPI
dashboard; this is the static fallback.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from ..graph.builder import dependency_subgraph

# Single-hue (hacker green) ramp by criticality, matching the dashboard palette.
_CRIT_COLOR = {
    "low": "#3a4838",
    "medium": "#16823f",
    "high": "#22c55e",
    "critical": "#79ff9c",
}


def export_pyvis(g: nx.DiGraph, out_path: str | Path) -> str | None:
    """Write an interactive HTML graph; return the path, or None if unavailable."""
    try:
        from pyvis.network import Network
    except Exception:
        return None

    dep = dependency_subgraph(g)
    net = Network(
        height="800px",
        width="100%",
        bgcolor="#0a0b0d",
        font_color="#f4f4f5",
        directed=True,
    )
    for s in dep.nodes:
        crit = g.nodes[s].get("criticality", "low")
        fan_in = dep.in_degree(s)
        net.add_node(
            s,
            label=g.nodes[s].get("name", s),
            color=_CRIT_COLOR.get(crit, "#4a463c"),
            size=10 + fan_in * 2,
            title=f"{g.nodes[s].get('name')} | {crit} | fan-in {fan_in}",
        )
    for u, v in dep.edges:
        net.add_edge(u, v, color="rgba(150,150,160,0.25)")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    net.write_html(str(out_path), notebook=False)
    return str(out_path)
