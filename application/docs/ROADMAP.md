# Roadmap — Service Risk Analytics

Six-month plan. Each month has a concrete deliverable and a definition of
done. Check items off as Claude Code (or you) completes them — this file is
the living checklist, `CLAUDE.md` is the constitution.

## Month 1 — Foundations

**Goal:** environment set up, first toy graph working end to end.

- [ ] Repo scaffolded, `requirements.txt` installs cleanly
- [ ] Learn/skim: Python typing, NetworkX basics, (optionally) Neo4j basics
- [ ] `src/opencybergraph/graph/builder.py`: build a *tiny* hand-written
      graph (5 services, 3 teams, a few releases/incidents) just to prove the
      schema in `docs/ARCHITECTURE.md` works
- [ ] One working query: "list all services with no owning team"

**Definition of done:** can run one script that builds a small graph and
prints a query result.

## Month 2 — Synthetic Dataset Generator

**Goal:** realistic, reproducible, open-source dataset generator.

- [ ] `src/opencybergraph/data_generation/entities.py` — Pydantic models for
      Team, Service, Release, Story, Defect, Incident
- [ ] `src/opencybergraph/data_generation/generator.py` — generates:
      ~100 services, ~15 teams, ~1000 stories, ~500 defects, ~100 incidents,
      with realistic dependency density and incident-severity distributions
- [ ] Fixed random seed for reproducibility (`--seed` CLI flag)
- [ ] `scripts/generate_dataset.py` CLI entrypoint, writes to
      `data/synthetic/`
- [ ] Unit tests: row counts, referential integrity (no orphaned foreign
      keys), no real-looking company names

**Definition of done:** `python scripts/generate_dataset.py --seed 42`
produces a full dataset from nothing, deterministically.

## Month 3 — Knowledge Graph Platform

**Goal:** full graph built from the generated dataset, with useful queries
and a first visualization.

- [ ] `GraphBuilder` loads all CSVs into a NetworkX graph matching the schema
- [ ] (Optional) Neo4j loader behind the same interface, via
      `docker/docker-compose.yml`
- [ ] At least 6 working queries, e.g.:
  - Services with no owning team
  - Highest fan-in service (most things depend on it)
  - Services more than N hops from any "critical" service
  - Defect density per service
  - MTTR trend per team
  - Blast radius of a given service (N-hop reachable set)
- [ ] First visualization: `pyvis` HTML export of the dependency graph,
      color-coded by criticality

**Definition of done:** `python scripts/build_graph.py` builds the graph and
prints results of all 6 queries; an HTML graph viz file is produced.

## Month 4 — Machine Learning

**Goal:** working risk prediction models with honest evaluation.

- [ ] `src/opencybergraph/ml/features.py` — turns graph + tabular data into
      a feature matrix (degree, centrality, blast radius, defect density,
      team velocity, days since last incident, etc.)
- [ ] `src/opencybergraph/ml/train.py` — trains baseline models:
      Random Forest and XGBoost, predicting incident probability per release
- [ ] `src/opencybergraph/ml/evaluate.py` — precision/recall/F1/AUC, with a
      train/test split that respects time (no future leakage)
- [ ] Feature importance plot — this is the most "research paper" artifact
      of the whole project

**Definition of done:** a benchmark table (model vs. AUC/F1) saved to
`docs/papers/benchmark_results.md`.

## Month 5 — Research Depth

**Goal:** push past the baseline; this is what separates the project from a
class assignment.

- [ ] Benchmark Random Forest vs. XGBoost vs. (stretch) a simple Graph
      Neural Network (`torch-geometric`) on the same task
- [ ] Ablation: how much does removing graph features (centrality, blast
      radius) hurt performance vs. a plain tabular baseline? (This is the
      core "why graph matters" result for the paper.)
- [ ] Error analysis: what kinds of releases does the model get wrong, and
      why? (write this up, don't just compute it)
- [ ] Polish the dataset for release: documentation, schema diagram, sample
      notebook showing how to load it

**Definition of done:** ablation table + error analysis written up in
`docs/papers/`.

## Month 6 — Build + Publish

**Goal:** ship the public artifacts.

- [ ] FastAPI service exposing: risk score by release, graph queries,
      blast-radius lookup
- [ ] Streamlit dashboard: interactive graph + risk heatmap + model
      explanation (feature importances) for a selected release
- [ ] `docs/papers/`: short paper (4–6 pages) — Problem, Related framing,
      Dataset, Method, Results, Limitations, Future work
- [ ] Tag a `v1.0` GitHub release; publish the synthetic dataset as a release
      asset or on a dataset host
- [ ] README polished for a first-time visitor: pitch, screenshot/GIF,
      quickstart, link to the paper
- [ ] (Stretch) submit to a student/undergrad research symposium or post on
      a relevant community (e.g. an open-source/ML student showcase)

**Definition of done:** see "Definition of done for the MVP" in `CLAUDE.md`
Section 8 — all boxes checked.

## If starting from a younger grade level (Class 9–12, less Python experience)

Simplify to **Service Risk Analytics Lite**:
- Skip ML entirely at first; focus on Months 1–3 (graph + queries + viz)
- Replace "predict incident probability" with simpler rule-based risk
  scoring (e.g. weighted sum of fan-in + defect count) — still produces a
  meaningful "risk heatmap" demo
- Still publish: a clean repo, a clear README, and a one-page write-up of
  what was learned, is a legitimate and strong artifact on its own
