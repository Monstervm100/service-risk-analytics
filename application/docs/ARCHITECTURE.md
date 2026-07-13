# Architecture — Service Risk Analytics

## 1. Problem statement

Organizations run Jira, GitHub, Confluence, release pipelines, and security
controls — yet incidents still happen. This project asks: **can we model an
organization's software delivery process as a knowledge graph and use that
graph to predict where the next incident is likely to come from?**

## 2. System overview

Five layers, built in order. Each layer's output is the next layer's input,
so the system can run end-to-end as `generate → build graph → train → serve`.

```mermaid
graph TB
    subgraph P1["Phase 1 · Data Layer"]
        A["Synthetic Data Generator<br/>(Faker + domain logic)"] --> B[("Synthetic dataset<br/>data/synthetic/*.csv")]
    end

    subgraph P2["Phase 2 · Graph Layer"]
        B --> C["GraphBuilder<br/>src/graph/builder.py"]
        C --> D[("Knowledge Graph<br/>NetworkX (dev) / Neo4j (scale)")]
        D --> E["Graph Queries<br/>centrality, dependency depth,<br/>blast radius"]
    end

    subgraph P3["Phase 3 · ML Layer"]
        E --> F["Feature Engineering<br/>src/ml/features.py"]
        F --> G["Models<br/>Random Forest / XGBoost /<br/>(stretch) Graph Neural Net"]
        G --> H["Risk Scores<br/>incident probability,<br/>release risk score"]
    end

    subgraph P4["Phase 4 · Serving Layer"]
        H --> I["FastAPI<br/>REST endpoints"]
        D --> I
        I --> J["Streamlit Dashboard<br/>graph view + risk heatmap"]
    end

    subgraph P5["Phase 5 · Research Output"]
        H --> K["Benchmark report"]
        E --> K
        K --> L["Research paper +<br/>published dataset +<br/>GitHub release"]
    end
```

## 3. Graph schema

This is the contract every layer depends on. Treat changes to this schema as
breaking changes — update this doc and all dependent code in the same commit.

### Nodes

| Node | Key properties |
|---|---|
| `Team` | `id`, `name`, `size`, `region` |
| `Service` | `id`, `name`, `criticality` (low/medium/high/critical), `tech_stack`, `team_id` |
| `Release` | `id`, `service_id`, `version`, `release_date`, `lines_changed` |
| `Story` | `id`, `title`, `type` (feature/bug/tech-debt), `points`, `team_id`, `sprint` |
| `Defect` | `id`, `severity`, `service_id`, `release_id`, `created_date`, `resolved_date` |
| `Incident` | `id`, `severity` (P1–P4), `service_id`, `release_id`, `detected_at`, `resolved_at`, `mttr_minutes` |

### Relationships

| Relationship | From → To | Meaning |
|---|---|---|
| `DEPENDS_ON` | Service → Service | Runtime/build dependency |
| `OWNED_BY` | Service → Team | Ownership |
| `HAS_RELEASE` | Service → Release | Deployment history |
| `IMPLEMENTED_IN` | Story → Release | Which release shipped a story |
| `FOUND_IN` | Defect → Release | Release that introduced the defect |
| `AFFECTS` | Defect → Service | Which service the defect lives in |
| `CAUSED_BY` | Incident → Defect | Root cause link (when known) |
| `OCCURRED_IN` | Incident → Release | Release active when incident happened |
| `IMPACTS` | Incident → Service | Service the incident was observed on |

This is intentionally close to what a real bank's Jira + GitHub + ServiceNow
data would look like structurally — without using any real bank data. That
realism is what makes the dataset and resulting paper credible.

## 4. Why graph + ML, not just ML on tabular data

A flat table of "release → did it cause an incident" throws away the most
interesting signal: **a service's position in the dependency graph**. A
service with high fan-in (many things depend on it) propagates failures
differently than a leaf service. Graph features — degree, betweenness
centrality, dependency depth, "blast radius" (number of services reachable
within N hops) — are the novel contribution worth writing a paper about, vs.
a generic tabular classifier.

## 5. Target variables for ML (Phase 3)

1. **Incident probability** — binary/probability: does a given release lead
   to an incident within 14 days of deployment?
2. **Release risk score** — continuous 0–1 score combining incident
   probability with blast radius (severity-weighted).
3. **(Stretch)** Incident propagation — given an incident on Service X,
   which downstream services are most likely to be impacted next?

## 6. Deployment model

- **Local dev:** everything runs in-process — NetworkX graph, SQLite/CSV
  data, Streamlit dashboard. No external services required. This is the
  default and what graders/reviewers will run.
- **Optional scale demo:** `docker/docker-compose.yml` spins up Neo4j; the
  same `GraphBuilder` interface writes to Neo4j instead of NetworkX, behind
  a config flag. This shows the project can scale without making local dev
  painful.

## 7. What NOT to build

To stay scoped for a 6-month solo/mentored project:
- No multi-tenant auth, no user accounts
- No real-time streaming ingestion — batch CSV generation is enough
- No custom frontend framework — Streamlit (and optionally a thin React
  view) is enough to demonstrate the idea
- No production Kubernetes deployment — Docker Compose is enough
