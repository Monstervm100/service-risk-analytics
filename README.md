# Service Risk Analytics

Predict where the next software incident is likely to come from **before** it
happens. Service Risk Analytics models a software organization as a knowledge
graph of teams, services, releases, defects, and incidents, then uses graph
analytics and machine learning to score the risk of each upcoming release.

All data is **synthetic** (generated in code from a fixed seed) so the project
is fully reproducible and safe to share. No real organization's data is used.

## The idea

A plain spreadsheet treats every release the same. But a release to a service
that fifty other services depend on is far more dangerous than a release to a
service nothing depends on. Service Risk Analytics captures that **position in
the dependency network** and shows it improves incident prediction.

## Key result

Adding graph features (fan-in, blast radius, centrality) to the model beats a
plain tabular baseline on a time-respecting train/test split:

| Model | AUC with graph features | AUC tabular-only | Lift |
|---|---|---|---|
| Random Forest | 0.835 | 0.814 | +0.021 |
| XGBoost | 0.787 | 0.774 | +0.013 |

## What is in this repository

| Folder | Purpose |
|---|---|
| [`application/`](application/) | The runnable project: data generator, knowledge graph, ML models, FastAPI backend, and the interactive dashboard. Start here to run it. |
| [`annotated-source/`](annotated-source/) | The same work reorganized into clearly-labeled folders for reading. Start at [`annotated-source/00_START_HERE.md`](annotated-source/00_START_HERE.md). |

## Quickstart

```bash
cd application

# one-time setup (Python 3.11)
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install -e .

# build the data, graph, and models, then launch the dashboard
.venv/Scripts/python scripts/run_all.py --seed 42
.venv/Scripts/python -m uvicorn opencybergraph.api.main:app
```

Then open http://127.0.0.1:8000/.

## Tech

Python 3.11 · pandas / numpy · NetworkX · scikit-learn + XGBoost · FastAPI ·
a custom dark HTML/CSS/JS dashboard · pytest (23 tests).

## License

MIT. All data is synthetic; no real organization's information is used.
