"""Deterministic synthetic-dataset generator (Phase 1).

Why this exists: the whole project must run on data that is realistic in
*structure* (dependency hubs, time-ordered releases, skewed incident severity)
yet contains no real organization's information. Given a fixed seed this
generator reproduces an identical dataset, which is what makes the downstream
graph + ML results reproducible and the dataset safe to publish.

Crucially, incidents are generated with a propensity that depends on graph
position (a service's fan-in / how many things depend on it), criticality,
change size, and recent defects. That correlation is *intentional*: it is the
signal the ML layer later tries to recover, and the reason graph features beat a
plain tabular baseline.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from . import entities as E

# --- Fabricated vocabularies (no real company names anywhere) ----------------
_TEAM_NAMES = [
    "Falcon", "Nimbus", "Quasar", "Atlas", "Meridian", "Cobalt", "Tundra",
    "Vortex", "Lumen", "Pioneer", "Onyx", "Zephyr", "Aurora", "Basalt",
    "Cinder", "Drift", "Halcyon", "Ironwood", "Juniper", "Kestrel",
]
_REGIONS = ["NA-East", "NA-West", "EU-Central", "EU-West", "APAC", "LATAM"]
_TECH = [
    "Python/FastAPI", "Java/Spring", "Go", "Node/TS", "Rust", "Kotlin",
    "C#/.NET", "Scala",
]
_SVC_PREFIX = [
    "auth", "ledger", "billing", "catalog", "search", "notify", "payments",
    "identity", "risk", "fraud", "gateway", "inventory", "pricing", "shipping",
    "analytics", "session", "profile", "wallet", "settlement", "kyc",
    "reconciliation", "onboarding", "reporting", "audit", "feed", "recommend",
    "cache", "scheduler", "router", "vault", "ingest", "export", "compliance",
    "messaging", "telemetry",
]
_SVC_SUFFIX = [
    "service", "api", "gateway", "worker", "engine", "core", "store", "hub",
    "manager", "processor",
]
_CRITICALITY = ["low", "medium", "high", "critical"]
_CRITICALITY_W = [0.35, 0.35, 0.20, 0.10]
_DEFECT_SEV = ["low", "medium", "high", "critical"]
_DEFECT_SEV_W = [0.40, 0.35, 0.20, 0.05]
_INC_SEV = ["P1", "P2", "P3", "P4"]
_INC_SEV_W = [0.05, 0.15, 0.45, 0.35]
_STORY_TYPE = ["feature", "bug", "tech-debt"]
_STORY_TYPE_W = [0.60, 0.25, 0.15]

_CRIT_NUM = {"low": 0.0, "medium": 1.0, "high": 2.0, "critical": 3.0}
# Target MTTR (minutes) by incident severity; sampled around these.
_MTTR_BASE = {"P1": 240, "P2": 600, "P3": 1800, "P4": 4320}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _zscore(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    if sd == 0:
        return np.zeros_like(x, dtype=float)
    return (x - x.mean()) / sd


class DatasetGenerator:
    """Generate a full, internally consistent synthetic dataset from a seed."""

    def __init__(
        self,
        seed: int = 42,
        n_teams: int = 15,
        n_services: int = 100,
        n_stories: int = 1000,
        n_defects: int = 500,
        window_days: int = 730,
    ) -> None:
        self.seed = seed
        self.n_teams = n_teams
        self.n_services = n_services
        self.n_stories = n_stories
        self.n_defects = n_defects
        self.window_days = window_days
        self.rng = np.random.default_rng(seed)
        # End of the simulated history is fixed (not "today") for reproducibility.
        self.end_date = date(2026, 1, 1)
        self.start_date = self.end_date - timedelta(days=window_days)

    # -- helpers --------------------------------------------------------------
    def _choice(self, options: list[str], weights: list[float]) -> str:
        return str(self.rng.choice(options, p=weights))

    # -- node generators ------------------------------------------------------
    def _gen_teams(self) -> list[E.Team]:
        teams = []
        names = list(self.rng.permutation(_TEAM_NAMES))
        for i in range(self.n_teams):
            base = names[i % len(names)]
            name = f"{base} Squad" if i < len(names) else f"{base} Squad {i}"
            teams.append(
                E.Team(
                    id=f"team-{i:03d}",
                    name=name,
                    size=int(self.rng.integers(3, 14)),
                    region=str(self.rng.choice(_REGIONS)),
                )
            )
        return teams

    def _gen_services(self, teams: list[E.Team]) -> list[E.Service]:
        services = []
        team_ids = [t.id for t in teams]
        used: set[str] = set()
        for i in range(self.n_services):
            name = f"{self.rng.choice(_SVC_PREFIX)}-{self.rng.choice(_SVC_SUFFIX)}"
            for _ in range(20):
                if name not in used:
                    break
                name = f"{self.rng.choice(_SVC_PREFIX)}-{self.rng.choice(_SVC_SUFFIX)}"
            if name in used:
                name = f"{name}-{i}"
            used.add(name)
            services.append(
                E.Service(
                    id=f"svc-{i:03d}",
                    name=name,
                    criticality=E.Criticality(
                        self._choice(_CRITICALITY, _CRITICALITY_W)
                    ),
                    tech_stack=str(self.rng.choice(_TECH)),
                    team_id=str(self.rng.choice(team_ids)),
                )
            )
        return services

    def _gen_dependencies(
        self, services: list[E.Service]
    ) -> list[tuple[str, str]]:
        """Build an acyclic DEPENDS_ON graph with preferential attachment.

        Service i may only depend on earlier services (j < i), which guarantees
        no cycles. Targets are chosen weighted by current in-degree + 1, so a
        few services accrue many dependents (realistic, heavy-tailed hubs).
        """
        n = len(services)
        in_deg = np.ones(n, dtype=float)
        edges: list[tuple[str, str]] = []
        seen: set[tuple[int, int]] = set()
        for i in range(1, n):
            k = int(self.rng.integers(0, min(4, i) + 1))
            if k == 0:
                continue
            weights = in_deg[:i] / in_deg[:i].sum()
            targets = self.rng.choice(i, size=min(k, i), replace=False, p=weights)
            for j in targets:
                edge = (i, int(j))
                if edge in seen:
                    continue
                seen.add(edge)
                edges.append((services[i].id, services[int(j)].id))
                in_deg[int(j)] += 1.0
        return edges

    def _fan_in(
        self, services: list[E.Service], edges: list[tuple[str, str]]
    ) -> dict[str, int]:
        """Count, per service, how many other services depend on it."""
        fan: dict[str, int] = {s.id: 0 for s in services}
        for _src, dst in edges:
            fan[dst] += 1
        return fan

    def _gen_releases(self, services: list[E.Service]) -> list[E.Release]:
        releases = []
        for s in services:
            n_rel = int(self.rng.integers(1, 9))
            days = sorted(
                int(self.rng.integers(0, self.window_days)) for _ in range(n_rel)
            )
            for r_idx, off in enumerate(days):
                releases.append(
                    E.Release(
                        id=f"{s.id}-r{r_idx:02d}",
                        service_id=s.id,
                        version=f"{1 + r_idx // 10}.{r_idx % 10}.0",
                        release_date=self.start_date + timedelta(days=off),
                        lines_changed=int(self.rng.integers(20, 5000)),
                    )
                )
        return releases

    def _gen_defects(self, releases: list[E.Release]) -> list[E.Defect]:
        if not releases:
            return []
        lines = np.array([r.lines_changed for r in releases], dtype=float)
        probs = lines / lines.sum()
        idx = self.rng.choice(len(releases), size=self.n_defects, p=probs)
        defects = []
        for d_i, ri in enumerate(idx):
            rel = releases[int(ri)]
            created = rel.release_date + timedelta(
                days=int(self.rng.integers(0, 30))
            )
            resolved = None
            if self.rng.random() < 0.75:
                resolved = created + timedelta(days=int(self.rng.integers(1, 45)))
            defects.append(
                E.Defect(
                    id=f"def-{d_i:04d}",
                    severity=E.Severity(self._choice(_DEFECT_SEV, _DEFECT_SEV_W)),
                    service_id=rel.service_id,
                    release_id=rel.id,
                    created_date=created,
                    resolved_date=resolved,
                )
            )
        return defects

    def _gen_stories(
        self, releases: list[E.Release], svc_team: dict[str, str]
    ) -> list[E.Story]:
        if not releases:
            return []
        idx = self.rng.integers(0, len(releases), size=self.n_stories)
        stories = []
        for s_i, ri in enumerate(idx):
            rel = releases[int(ri)]
            stories.append(
                E.Story(
                    id=f"story-{s_i:04d}",
                    title=f"Work item {s_i:04d}",
                    type=E.StoryType(self._choice(_STORY_TYPE, _STORY_TYPE_W)),
                    points=int(self.rng.choice([1, 2, 3, 5, 8, 13])),
                    team_id=svc_team[rel.service_id],
                    sprint=f"S{1 + s_i % 26:02d}",
                    release_id=rel.id,
                )
            )
        return stories

    def _gen_incidents(
        self,
        releases: list[E.Release],
        services: list[E.Service],
        defects: list[E.Defect],
        fan_in: dict[str, int],
    ) -> list[E.Incident]:
        """Sample incidents per release with graph-aware propensity.

        p(incident within 14d) rises with the impacted service's fan-in,
        criticality, the release's change size, and how many defects the release
        introduced. This is the learnable signal for Phase 3.
        """
        svc_crit = {s.id: _CRIT_NUM[s.criticality.value] for s in services}
        defects_per_rel: dict[str, int] = {}
        defects_by_rel: dict[str, list[str]] = {}
        for d in defects:
            defects_per_rel[d.release_id] = defects_per_rel.get(d.release_id, 0) + 1
            defects_by_rel.setdefault(d.release_id, []).append(d.id)

        fan_arr = np.array([fan_in[r.service_id] for r in releases], dtype=float)
        crit_arr = np.array([svc_crit[r.service_id] for r in releases], dtype=float)
        lines_arr = np.array([r.lines_changed for r in releases], dtype=float)
        def_arr = np.array(
            [defects_per_rel.get(r.id, 0) for r in releases], dtype=float
        )

        # Bias term tuned so ~22% of releases produce an incident.
        logits = (
            -1.25
            + 0.95 * _zscore(fan_arr)
            + 0.70 * _zscore(crit_arr)
            + 0.55 * _zscore(lines_arr)
            + 0.60 * _zscore(def_arr)
            + self.rng.normal(0, 0.4, size=len(releases))
        )
        probs = _sigmoid(logits)
        draws = self.rng.random(len(releases))

        incidents = []
        inc_i = 0
        for k, rel in enumerate(releases):
            if draws[k] >= probs[k]:
                continue
            detected = datetime(
                rel.release_date.year,
                rel.release_date.month,
                rel.release_date.day,
            ) + timedelta(
                days=int(self.rng.integers(0, 14)),
                hours=int(self.rng.integers(0, 24)),
            )
            sev = self._choice(_INC_SEV, _INC_SEV_W)
            mttr = int(
                max(15, self.rng.normal(_MTTR_BASE[sev], _MTTR_BASE[sev] * 0.3))
            )
            resolved = detected + timedelta(minutes=mttr)
            caused = None
            rel_defects = defects_by_rel.get(rel.id, [])
            if rel_defects and self.rng.random() < 0.6:
                caused = str(self.rng.choice(rel_defects))
            incidents.append(
                E.Incident(
                    id=f"inc-{inc_i:04d}",
                    severity=E.IncidentSeverity(sev),
                    service_id=rel.service_id,
                    release_id=rel.id,
                    detected_at=detected,
                    resolved_at=resolved,
                    mttr_minutes=mttr,
                    caused_by_defect_id=caused,
                )
            )
            inc_i += 1
        return incidents

    # -- public API -----------------------------------------------------------
    def generate_all(self) -> dict[str, pd.DataFrame]:
        """Generate every table and return them as a dict of DataFrames."""
        teams = self._gen_teams()
        services = self._gen_services(teams)
        edges = self._gen_dependencies(services)
        fan_in = self._fan_in(services, edges)
        releases = self._gen_releases(services)
        defects = self._gen_defects(releases)
        svc_team = {s.id: s.team_id for s in services}
        stories = self._gen_stories(releases, svc_team)
        incidents = self._gen_incidents(releases, services, defects, fan_in)

        return {
            "teams": pd.DataFrame([t.model_dump() for t in teams]),
            "services": pd.DataFrame([s.model_dump(mode="json") for s in services]),
            "dependencies": pd.DataFrame(
                edges, columns=["src_service_id", "dst_service_id"]
            ),
            "releases": pd.DataFrame([r.model_dump(mode="json") for r in releases]),
            "stories": pd.DataFrame([s.model_dump(mode="json") for s in stories]),
            "defects": pd.DataFrame([d.model_dump(mode="json") for d in defects]),
            "incidents": pd.DataFrame(
                [i.model_dump(mode="json") for i in incidents]
            ),
        }

    def to_csv(
        self, out_dir, tables: dict[str, pd.DataFrame] | None = None
    ) -> dict[str, str]:
        """Write all tables to ``out_dir`` as CSV; return name -> path map."""
        from pathlib import Path

        from ..config import CSV_FILES

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        tables = tables if tables is not None else self.generate_all()
        written: dict[str, str] = {}
        for name, df in tables.items():
            path = out / CSV_FILES[name]
            df.to_csv(path, index=False)
            written[name] = str(path)
        return written
