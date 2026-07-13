"""Typed API response models (Phase 4).

Why this exists: declaring response shapes as Pydantic models gives the FastAPI
app accurate OpenAPI docs and a stable contract for the frontend to code
against, instead of returning loosely-typed dicts.
"""

from __future__ import annotations

from pydantic import BaseModel


class Summary(BaseModel):
    services: int
    teams: int
    releases: int
    incidents: int
    defects: int
    high_risk_services: int
    primary_model: str
    model_auc: float | None = None


class ServiceRisk(BaseModel):
    service_id: str
    name: str
    criticality: str
    team_id: str | None = None
    team_name: str | None = None
    fan_in: int
    blast_radius: int
    risk: float
    incident_probability: float


class FeatureContribution(BaseModel):
    feature: str
    value: float
    contribution: float
    group: str


class ReleaseRisk(BaseModel):
    release_id: str
    service_id: str
    service_name: str
    version: str | None = None
    release_date: str | None = None
    incident_probability: float
    release_risk: float
    blast_radius: int
    top_contributors: list[FeatureContribution]


class ImpactedService(BaseModel):
    service_id: str
    name: str
    hops: int


class BlastRadiusResp(BaseModel):
    service_id: str
    name: str | None = None
    hops: int
    count: int
    impacted: list[ImpactedService]


class GraphNode(BaseModel):
    id: str
    name: str
    criticality: str
    risk: float
    fan_in: int
    blast_radius: int
    team_id: str | None = None


class GraphEdge(BaseModel):
    source: str
    target: str


class GraphData(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class QueryResult(BaseModel):
    name: str
    columns: list[str]
    rows: list[dict]
