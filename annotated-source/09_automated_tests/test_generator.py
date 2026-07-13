"""Tests for the synthetic data generator (Phase 1)."""

from __future__ import annotations

import re

import pandas as pd

from opencybergraph.data_generation.generator import _TEAM_NAMES, DatasetGenerator


def test_determinism_same_seed():
    a = DatasetGenerator(seed=123, n_services=20, n_teams=4).generate_all()
    b = DatasetGenerator(seed=123, n_services=20, n_teams=4).generate_all()
    for name in a:
        pd.testing.assert_frame_equal(a[name], b[name])


def test_different_seed_differs():
    a = DatasetGenerator(seed=1, n_services=30).generate_all()
    b = DatasetGenerator(seed=2, n_services=30).generate_all()
    assert not a["services"].equals(b["services"])


def test_row_counts():
    t = DatasetGenerator(
        seed=42, n_services=100, n_teams=15, n_stories=1000, n_defects=500
    ).generate_all()
    assert len(t["teams"]) == 15
    assert len(t["services"]) == 100
    assert len(t["stories"]) == 1000
    assert len(t["defects"]) == 500
    assert len(t["incidents"]) > 0  # propensity-driven, but should be non-empty


def test_referential_integrity():
    t = DatasetGenerator(seed=5, n_services=40).generate_all()
    team_ids = set(t["teams"]["id"])
    svc_ids = set(t["services"]["id"])
    rel_ids = set(t["releases"]["id"])

    assert set(t["services"]["team_id"]).issubset(team_ids)
    assert set(t["releases"]["service_id"]).issubset(svc_ids)
    assert set(t["defects"]["release_id"]).issubset(rel_ids)
    assert set(t["defects"]["service_id"]).issubset(svc_ids)
    assert set(t["stories"]["release_id"]).issubset(rel_ids)
    assert set(t["incidents"]["release_id"]).issubset(rel_ids)
    # dependencies are acyclic-friendly: never self-referential
    deps = t["dependencies"]
    assert (deps["src_service_id"] != deps["dst_service_id"]).all()


def test_no_real_company_names():
    t = DatasetGenerator(seed=9, n_services=60).generate_all()
    # Service names are a closed [a-z]+-[a-z]+ vocabulary, never real brands.
    pat = re.compile(r"^[a-z]+-[a-z]+(-\d+)?$")
    assert t["services"]["name"].map(lambda s: bool(pat.match(s))).all()
    # Team base names come only from the fabricated list.
    bases = {n.split(" ")[0] for n in t["teams"]["name"]}
    assert bases.issubset(set(_TEAM_NAMES))


def test_dates_are_sane():
    t = DatasetGenerator(seed=11, n_services=30).generate_all()
    d = t["defects"]
    resolved = d.dropna(subset=["resolved_date"])
    assert (
        pd.to_datetime(resolved["resolved_date"])
        >= pd.to_datetime(resolved["created_date"])
    ).all()
    inc = t["incidents"]
    assert (
        pd.to_datetime(inc["resolved_at"]) >= pd.to_datetime(inc["detected_at"])
    ).all()
