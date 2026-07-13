"""FastAPI app: risk-score + graph-query endpoints and the dashboard (Phase 4).

Why this exists: this is the serving layer. It exposes the precomputed risk
scores and graph queries as a typed JSON API, and serves the static dark-themed
dashboard from ``api/static`` so the whole product runs from a single
``uvicorn`` process with no separate frontend server.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .. import config
from ..graph import queries as Q
from . import schemas as S
from .state import get_state

app = FastAPI(
    title="Service Risk Analytics API",
    version="1.0.0",
    description=(
        "Predict software incident and release risk from the org knowledge "
        "graph. All data is synthetic."
    ),
)

# Local dev: allow the dashboard (and notebooks) to call the API freely.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _warm_state() -> None:
    """Pre-build the graph + model at server startup.

    Without this, the *first* request to any endpoint triggers the model build
    (several seconds), and the browser's parallel boot fetches time out and
    show the "could not reach API" banner. Warming here makes the API ready
    before uvicorn starts accepting requests.
    """
    get_state()


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/summary", response_model=S.Summary)
def summary() -> dict:
    return get_state().summary()


@app.get("/api/services", response_model=list[S.ServiceRisk])
def services() -> list[dict]:
    return get_state().list_services()


@app.get("/api/services/{service_id}")
def service_detail(service_id: str) -> dict:
    svc = get_state().get_service(service_id)
    if svc is None:
        raise HTTPException(status_code=404, detail="service not found")
    return svc


@app.get(
    "/api/services/{service_id}/blast-radius", response_model=S.BlastRadiusResp
)
def blast_radius(service_id: str, hops: int = Query(default=3, ge=1, le=8)) -> dict:
    st = get_state()
    if service_id not in st.service_risk:
        raise HTTPException(status_code=404, detail="service not found")
    return st.blast_radius(service_id, hops=hops)


@app.get("/api/releases/{release_id}/risk", response_model=S.ReleaseRisk)
def release_risk(release_id: str) -> dict:
    rr = get_state().release_risk(release_id)
    if rr is None:
        raise HTTPException(status_code=404, detail="release not found")
    return rr


@app.get("/api/graph", response_model=S.GraphData)
def graph(limit: int | None = Query(default=None, ge=1, le=1000)) -> dict:
    return get_state().graph_data(limit=limit)


@app.get("/api/queries")
def query_names() -> dict:
    return {"queries": list(Q.NAMED_QUERIES.keys())}


@app.get("/api/query/{name}", response_model=S.QueryResult)
def run_query(name: str) -> dict:
    res = get_state().run_query(name)
    if res is None:
        raise HTTPException(status_code=404, detail="unknown query")
    return res


# --- Static dashboard --------------------------------------------------------
# Mounted last so /api/* always wins. html=True serves index.html at "/".
# We disable browser caching of the dashboard assets so that any local edit
# (palette swap, JS fix, ...) is picked up on the next page load. Without this
# the browser holds onto a stale styles.css / app.js and stale "Could not
# reach the API" UI sticks around long after the underlying bug is gone.
_NO_CACHE = {
    "Cache-Control": "no-store, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}


class _NoCacheStatic(StaticFiles):
    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers.update(_NO_CACHE)
        return resp


if config.STATIC_DIR.exists():

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(
            str(config.STATIC_DIR / "index.html"), headers=_NO_CACHE
        )

    app.mount(
        "/",
        _NoCacheStatic(directory=str(config.STATIC_DIR), html=True),
        name="static",
    )
