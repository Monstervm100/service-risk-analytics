# Roadmap (3-Month Track) — Service Risk Analytics

A compressed version of `ROADMAP.md` for a 3-month timeline (e.g. summer
break, a single semester, or a tighter deadline like an application or
symposium cutoff). Same five phases, same definitions of done — just no
slack time between them. Broken down by week instead of by month so progress
is easier to track against a hard deadline.

If a week's box isn't checked by the end of that week, that's the signal to
cut scope (see "What to cut first" at the bottom) rather than let later
phases slip.

## Month 1 — Data + Graph (Phases 1 & 2)

### Week 1 — Setup + schema
- [ ] Repo scaffolded, `requirements.txt` installs cleanly
- [ ] Skim NetworkX basics (skip Neo4j unless you already know SQL/graph DBs)
- [ ] Lock the graph schema in `docs/ARCHITECTURE.md` (don't redesign later)
- [ ] Hand-written toy graph (5 services, 3 teams) proves the schema works

### Week 2 — Synthetic data generator
- [ ] Pydantic models for Team, Service, Release, Story, Defect, Incident
- [ ] Generator produces ~100 services, ~15 teams, ~500 defects, ~100
      incidents, with a fixed `--seed`
- [ ] Unit tests: row counts, referential integrity, no real-looking names

### Week 3 — Knowledge graph build
- [ ] `GraphBuilder` loads the dataset into NetworkX, matching the schema
- [ ] 6 working queries (fan-in, blast radius, defect density, etc. — see
      `ROADMAP.md` Month 3 for the full list)
- [ ] `pyvis` HTML export of the dependency graph, color-coded by criticality

### Week 4 — Buffer / catch-up
- [ ] Use this week to finish anything from Weeks 1–3 that slipped
- [ ] If on schedule: start drafting feature ideas for Month 2's ML work

**End-of-month checkpoint:** dataset generates deterministically, graph
builds from it, 6 queries run, one visualization exists.

## Month 2 — Machine Learning (Phase 3, compressed)

### Week 5 — Feature engineering
- [ ] `features.py`: degree, centrality, blast radius, defect density, team
      velocity, days-since-last-incident, etc., joined into one feature
      matrix per release

### Week 6 — Baseline models
- [ ] Train Random Forest and XGBoost predicting incident probability
- [ ] Time-respecting train/test split (no future leakage)
- [ ] Precision/recall/F1/AUC for both models

### Week 7 — The result that makes this a research project
- [ ] Ablation: graph features vs. plain tabular baseline — this is the
      single most important number in the whole project
- [ ] Feature importance plot
- [ ] Skip the GNN stretch goal entirely on a 3-month timeline unless Weeks
      5–6 finished early

### Week 8 — Buffer / write-up start
- [ ] Catch up anything slipped
- [ ] Draft `docs/papers/benchmark_results.md` with the comparison table

**End-of-month checkpoint:** a benchmark table + one ablation result exist
and are written down, not just in a notebook.

## Month 3 — Serving, Dashboard, Publish (Phases 4 & 5, compressed)

### Week 9 — API
- [ ] FastAPI endpoints: risk score by release, graph queries, blast-radius
      lookup
- [ ] Skip auth, skip anything multi-tenant — single-user, local-only is fine

### Week 10 — Dashboard
- [ ] Streamlit dashboard: graph view + risk heatmap + feature-importance
      panel for a selected release
- [ ] This is the demo-able artifact — prioritize it looking good in a
      screen-recording over having every feature

### Week 11 — Write the paper
- [ ] `docs/papers/`: 4–6 pages — Problem, Dataset, Method, Results
      (including the ablation), Limitations, Future work
- [ ] Polish README: pitch, screenshot/GIF, quickstart that actually works
      on a clean checkout

### Week 12 — Ship
- [ ] Tag `v1.0` GitHub release
- [ ] Publish the synthetic dataset as a release asset
- [ ] (Stretch, only if time remains) submit to a student symposium or
      relevant open-source/ML showcase

**End-of-quarter checkpoint:** everything in `CLAUDE.md` Section 8
("Definition of done for the MVP") is checked.

## What to cut first if behind schedule

In priority order — cut from the bottom up, keep everything above it:

1. Neo4j / Docker scale demo (NetworkX-only is a complete, credible project)
2. GNN comparison (Random Forest vs. XGBoost is already a real benchmark)
3. React frontend polish (Streamlit is enough)
4. Conference/symposium submission (the paper + repo stand on their own)
5. Number of graph queries (6 is the target, 3 solid ones is acceptable)

Never cut: the synthetic data generator, the graph build, at least one
trained model, and the written results — those are the load-bearing parts
of the story ("what important problem did you investigate, and what did you
find").
