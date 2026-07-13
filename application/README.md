# Service Risk Analytics

> An open-source, AI-powered knowledge graph platform for modeling
> enterprise software risk — predicting incident and release risk from how
> services, teams, releases, and defects are connected.

Organizations run Jira, GitHub, release pipelines, and security controls —
yet incidents still happen. This project asks: **can a knowledge graph of an
organization's software delivery process predict where the next incident is
likely to come from, before it happens?**

This is a research project, not a commercial product. See
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for system design and
[`docs/ROADMAP.md`](docs/ROADMAP.md) for the build plan. If you're using
Claude Code (or another AI coding agent) to help build this, start by
reading [`CLAUDE.md`](CLAUDE.md).

## Why graphs, not just tables

A flat "did this release cause an incident" table throws away the most
interesting signal: a service's position in the dependency graph. A service
with many dependents propagates failure differently than a leaf service.
This project's core contribution is showing how much graph-derived features
(centrality, dependency depth, blast radius) improve risk prediction over a
plain tabular baseline.

## Quickstart

```bash
git clone <your-fork-url> opencybergraph
cd opencybergraph
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Everything in one command: generate -> build graph -> train -> evaluate
python scripts/run_all.py --seed 42

# Then launch the API + interactive dashboard (one process)
uvicorn opencybergraph.api.main:app --reload
# open http://127.0.0.1:8000/
```

Prefer step by step? Run them individually:

```bash
python scripts/generate_dataset.py --seed 42   # 1. synthetic dataset -> data/synthetic/
python scripts/build_graph.py                  # 2. build graph + run the 6 queries
python -m opencybergraph.ml.train              # 3. train Random Forest + XGBoost
python -m opencybergraph.ml.evaluate           # 4. ablation + docs/papers/benchmark_results.md
uvicorn opencybergraph.api.main:app --reload   # 5. API + dashboard at http://127.0.0.1:8000/
```

The dashboard is a custom dark, single-accent (amber on black) UI served
directly by FastAPI — no separate frontend server. A lighter Streamlit view is
also available (`streamlit run src/opencybergraph/viz/dashboard.py`).

## Project status

The full MVP pipeline (Phases 1–4) is built: synthetic data generator,
NetworkX knowledge graph + queries, Random Forest / XGBoost risk models with a
graph-vs-tabular ablation, a typed FastAPI service, and a custom dark dashboard.
See checkboxes in [`docs/ROADMAP.md`](docs/ROADMAP.md) for detail and the
remaining Phase 5 (research write-up) items.

## Dataset

All data in this project is synthetically generated — no real organization's
data is used anywhere. The generator and schema are documented in
`docs/ARCHITECTURE.md`. The generated dataset is intended to be published
openly once stable (see Month 6 of the roadmap).

## License

MIT — see [`LICENSE`](LICENSE).
