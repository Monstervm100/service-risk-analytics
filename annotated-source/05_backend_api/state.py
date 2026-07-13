"""Application state: load the graph + model once, serve risk scores (Phase 4).

Why this exists: the API and dashboard both need the same precomputed view -
the graph, per-release incident probabilities, and per-service risk. Computing
it once at startup (here) keeps every request fast and guarantees the dashboard
and API agree on the numbers.

Risk scoring: ``release_risk`` combines the model's incident probability with
the service's blast radius (a proxy for blast severity), then min-max normalises
to 0..1 so the dashboard heatmap is comparable across releases.
"""

from __future__ import annotations

import json

import joblib

from .. import config
from ..graph import queries as Q
from ..graph.builder import GraphBuilder, nodes_of_type
from ..ml import features as F
from ..ml.train import build_models

HIGH_RISK_THRESHOLD = 0.66


class AppState:
    """Holds the loaded graph, model, and precomputed risk tables."""

    def __init__(self) -> None:
        self.graph = GraphBuilder().build()
        self.feat_df = F.build_feature_matrix(self.graph)
        self.feature_cols = F.feature_columns(use_graph=True)
        self.model, self.primary_name, self.model_auc = self._load_or_train()
        self.importances = self._importances()
        self._score_releases()
        self._aggregate_services()

    # -- loading --------------------------------------------------------------
    def _load_or_train(self):
        metrics_path = config.MODELS_DIR / "metrics.json"
        if metrics_path.exists():
            try:
                meta = json.loads(metrics_path.read_text())
                name = meta.get("primary_model")
                auc = meta.get("models", {}).get(name, {}).get("auc")
                model_path = config.MODELS_DIR / f"{name}.joblib"
                if model_path.exists():
                    # Trusted artifact: produced locally by our own ml/train.py
                    # and written under ml/models/. Not loaded from any external
                    # or user-supplied source, so joblib/pickle is safe here.
                    return joblib.load(model_path), name, auc
            except Exception:
                pass
        # Fallback: train a RandomForest in-memory so the API works standalone.
        train_df, _ = F.time_split(self.feat_df)
        X, y = F.matrix(train_df, use_graph=True)
        model = build_models()["RandomForest"]
        model.fit(X, y)
        return model, "RandomForest (in-memory)", None

    def _importances(self) -> dict[str, float]:
        imp = getattr(self.model, "feature_importances_", None)
        if imp is None:
            return {c: 0.0 for c in self.feature_cols}
        return dict(zip(self.feature_cols, (float(v) for v in imp)))

    # -- scoring --------------------------------------------------------------
    def _score_releases(self) -> None:
        X = self.feat_df[self.feature_cols].to_numpy(dtype=float)
        proba = self.model.predict_proba(X)[:, 1]
        self.feat_df["incident_probability"] = proba

        blast = self.feat_df["blast_radius"].to_numpy(dtype=float)
        max_blast = blast.max() if blast.size and blast.max() > 0 else 1.0
        norm_blast = blast / max_blast
        raw = proba * (0.4 + 0.6 * norm_blast)
        lo, hi = raw.min(), raw.max()
        risk = (raw - lo) / (hi - lo) if hi > lo else raw
        self.feat_df["release_risk"] = risk

        # Cache feature means/stds for contribution explanations.
        self._mean = self.feat_df[self.feature_cols].mean()
        self._std = self.feat_df[self.feature_cols].std().replace(0, 1.0)

    def _aggregate_services(self) -> None:
        # Map service -> team and team names.
        self.svc_team: dict[str, str] = {}
        for svc in nodes_of_type(self.graph, "Service"):
            for _u, v, d in self.graph.out_edges(svc, data=True):
                if d.get("rel") == "OWNED_BY":
                    self.svc_team[svc] = v

        # Current service risk = risk of its most recent release.
        df = self.feat_df.sort_values("release_date")
        latest = df.groupby("service_id").tail(1).set_index("service_id")
        self.service_risk = {}
        for svc, row in latest.iterrows():
            team = self.svc_team.get(svc)
            self.service_risk[svc] = {
                "service_id": svc,
                "name": row["service_name"],
                "criticality": self.graph.nodes[svc].get("criticality"),
                "team_id": team,
                "team_name": self.graph.nodes[team].get("name") if team else None,
                "fan_in": int(row["fan_in"]),
                "blast_radius": int(row["blast_radius"]),
                "risk": round(float(row["release_risk"]), 4),
                "incident_probability": round(
                    float(row["incident_probability"]), 4
                ),
            }

    # -- public accessors -----------------------------------------------------
    def summary(self) -> dict:
        high = sum(
            1
            for s in self.service_risk.values()
            if s["risk"] >= HIGH_RISK_THRESHOLD
        )
        return {
            "services": len(nodes_of_type(self.graph, "Service")),
            "teams": len(nodes_of_type(self.graph, "Team")),
            "releases": len(nodes_of_type(self.graph, "Release")),
            "incidents": len(nodes_of_type(self.graph, "Incident")),
            "defects": len(nodes_of_type(self.graph, "Defect")),
            "high_risk_services": high,
            "primary_model": self.primary_name,
            "model_auc": self.model_auc,
        }

    def list_services(self) -> list[dict]:
        return sorted(
            self.service_risk.values(), key=lambda s: s["risk"], reverse=True
        )

    def get_service(self, service_id: str) -> dict | None:
        svc = self.service_risk.get(service_id)
        if svc is None:
            return None
        releases = (
            self.feat_df[self.feat_df["service_id"] == service_id]
            .sort_values("release_date")
            .to_dict("records")
        )
        out = dict(svc)
        out["releases"] = [
            {
                "release_id": r["release_id"],
                "release_date": str(r["release_date"])[:10],
                "incident_probability": round(float(r["incident_probability"]), 4),
                "release_risk": round(float(r["release_risk"]), 4),
            }
            for r in releases
        ]
        return out

    def _contributions(self, row) -> list[dict]:
        out = []
        for feat in self.feature_cols:
            z = (row[feat] - self._mean[feat]) / self._std[feat]
            contrib = self.importances.get(feat, 0.0) * float(z)
            out.append(
                {
                    "feature": feat,
                    "value": round(float(row[feat]), 4),
                    "contribution": round(contrib, 4),
                    "group": "graph" if feat in F.GRAPH_FEATURES else "tabular",
                }
            )
        out.sort(key=lambda c: abs(c["contribution"]), reverse=True)
        return out[:4]

    def release_risk(self, release_id: str) -> dict | None:
        sub = self.feat_df[self.feat_df["release_id"] == release_id]
        if sub.empty:
            return None
        row = sub.iloc[0]
        return {
            "release_id": release_id,
            "service_id": row["service_id"],
            "service_name": row["service_name"],
            "version": self.graph.nodes[release_id].get("version"),
            "release_date": str(row["release_date"])[:10],
            "incident_probability": round(float(row["incident_probability"]), 4),
            "release_risk": round(float(row["release_risk"]), 4),
            "blast_radius": int(row["blast_radius"]),
            "top_contributors": self._contributions(row),
        }

    def blast_radius(self, service_id: str, hops: int = 3) -> dict:
        return Q.blast_radius(self.graph, service_id, hops=hops)

    def run_query(self, name: str) -> dict | None:
        fn = Q.NAMED_QUERIES.get(name)
        if fn is None:
            return None
        df = fn(self.graph)
        return {
            "name": name,
            "columns": list(df.columns),
            "rows": df.head(200).to_dict("records"),
        }

    def graph_data(self, limit: int | None = None) -> dict:
        """Service dependency graph with risk, for the frontend canvas."""
        services = nodes_of_type(self.graph, "Service")
        if limit:
            ranked = sorted(
                services,
                key=lambda s: self.service_risk.get(s, {}).get("risk", 0),
                reverse=True,
            )
            keep = set(ranked[:limit])
        else:
            keep = set(services)
        nodes = []
        for s in services:
            if s not in keep:
                continue
            r = self.service_risk.get(s, {})
            nodes.append(
                {
                    "id": s,
                    "name": r.get("name", s),
                    "criticality": r.get("criticality", "low"),
                    "risk": r.get("risk", 0.0),
                    "fan_in": r.get("fan_in", 0),
                    "blast_radius": r.get("blast_radius", 0),
                    "team_id": r.get("team_id"),
                }
            )
        edges = [
            {"source": u, "target": v}
            for u, v, d in self.graph.edges(data=True)
            if d.get("rel") == "DEPENDS_ON" and u in keep and v in keep
        ]
        return {"nodes": nodes, "edges": edges}


_STATE: AppState | None = None


def get_state() -> AppState:
    """Lazy singleton: build app state on first access."""
    global _STATE
    if _STATE is None:
        _STATE = AppState()
    return _STATE
