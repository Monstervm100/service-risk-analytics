"""Pydantic models for every node type in the knowledge graph.

Why this exists: these models are the *typed contract* for the synthetic data.
Validating rows through them guarantees referential sanity (valid enums, dates
that make sense) before anything is written to CSV or loaded into the graph.
The field set mirrors the schema in docs/ARCHITECTURE.md exactly.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum

from pydantic import BaseModel, Field, model_validator


class Criticality(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class StoryType(str, Enum):
    FEATURE = "feature"
    BUG = "bug"
    TECH_DEBT = "tech-debt"


class Severity(str, Enum):
    """Defect severity (low..critical)."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class IncidentSeverity(str, Enum):
    """Incident severity on the standard P1 (worst) .. P4 (mildest) scale."""

    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


class Team(BaseModel):
    id: str
    name: str
    size: int = Field(ge=1)
    region: str


class Service(BaseModel):
    id: str
    name: str
    criticality: Criticality
    tech_stack: str
    team_id: str


class Release(BaseModel):
    id: str
    service_id: str
    version: str
    release_date: date
    lines_changed: int = Field(ge=0)


class Story(BaseModel):
    id: str
    title: str
    type: StoryType
    points: int = Field(ge=1)
    team_id: str
    sprint: str
    release_id: str  # IMPLEMENTED_IN


class Defect(BaseModel):
    id: str
    severity: Severity
    service_id: str  # AFFECTS
    release_id: str  # FOUND_IN
    created_date: date
    resolved_date: date | None = None

    @model_validator(mode="after")
    def _resolved_after_created(self) -> "Defect":
        if self.resolved_date is not None and self.resolved_date < self.created_date:
            raise ValueError("resolved_date cannot precede created_date")
        return self


class Incident(BaseModel):
    id: str
    severity: IncidentSeverity
    service_id: str  # IMPACTS
    release_id: str  # OCCURRED_IN
    detected_at: datetime
    resolved_at: datetime | None = None
    mttr_minutes: int | None = Field(default=None, ge=0)
    caused_by_defect_id: str | None = None  # CAUSED_BY (when root cause known)

    @model_validator(mode="after")
    def _resolved_after_detected(self) -> "Incident":
        if self.resolved_at is not None and self.resolved_at < self.detected_at:
            raise ValueError("resolved_at cannot precede detected_at")
        return self
