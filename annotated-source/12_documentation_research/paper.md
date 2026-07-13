# Service Risk Analytics: Predicting Software Incident Risk from the Organizational Dependency Graph

*A reproducible, synthetic-data study of how graph position predicts release-level incident probability.*

**Status:** draft v1.0
**Code + dataset:** this repository
**Random seed used throughout:** 42

---

## Abstract

We model an enterprise software organization as a directed knowledge graph of
teams, services, releases, defects, and incidents, then ask whether a service's
*position* in that graph carries predictive signal about whether its next
release will cause an incident. On a fully synthetic dataset of 100 services,
15 teams, 440 releases, 500 defects, and 124 incidents over a 730-day window,
two baseline classifiers (Random Forest and XGBoost) are trained on a
time-respecting split. The headline result is an **ablation**: identical models
trained with and without the five graph-derived features show a positive AUC
lift of **+0.0205** for Random Forest and **+0.013** for XGBoost. Graph
position therefore adds signal beyond ordinary tabular release metadata, and
the lift is concentrated in two features (`blast_radius` and `pagerank`). The
dataset, code, and trained models are released under MIT licence; all entities
are fabricated and no real organization's data is used.

---

## 1. Problem

Software outages keep happening despite ubiquitous use of issue trackers,
release pipelines, and CI dashboards. Existing dashboards treat each release
as an isolated event: change size, defect count, test coverage. They ignore
the obvious fact that a release of a heavily-depended-upon service is not the
same kind of event as a release of a leaf service. A bug in `auth-core` ripples
through fifty downstream services. A bug in a one-team-only batch worker does
not. The position in the dependency network is information the row-by-row view
discards.

This project asks a narrow, testable version of that intuition:

> Given a release that is about to ship, can the probability that it will
> cause an incident within 14 days be predicted from the service's
> *graph features* (fan-in, blast radius, centrality) in addition to its
> tabular release metadata (lines changed, recent defects, criticality)?

We deliberately focus on the *additional* signal from graph features, not on
absolute model quality, because the question of interest is *whether the
network matters*, not whether incidents are predictable at all.

## 2. Related framing

Two strands of work motivate the design.

- **Bug-prediction literature** (Nagappan, Hassan, Zimmermann and others)
  consistently finds that change-size and prior-defect features are strong
  release-level predictors of defect injection. We reproduce this: in our
  feature importance ranking, `lines_changed` (0.23) and `defect_count` (0.18)
  are the top two features. Our contribution is not these features; it is the
  *additional* signal once they are already used.
- **Service-dependency analytics** in production reliability tools (e.g.
  service maps in modern observability platforms) display blast radius as a
  qualitative aid for operators. To our knowledge they do not feed that
  topology into a predictive model. We do.

## 3. Dataset

All data is generated in code by [DatasetGenerator](../../src/opencybergraph/data_generation/generator.py)
from a single random seed. Setting the seed reproduces the dataset byte for
byte, which is what makes the downstream benchmark reproducible and the
dataset safe to publish.

### 3.1 Schema

| Node type | Count | Key fields |
|---|---|---|
| Team | 15 | name, size, region |
| Service | 100 | name, criticality, tech stack, owning team |
| Release | 440 | service, version, release_date, lines_changed |
| Story | 1000 | type (feature / bug / tech-debt), points, sprint, release |
| Defect | 500 | severity, created_date, resolved_date, release |
| Incident | 124 | severity (P1..P4), detected_at, mttr_minutes, release |

Edges follow the schema in [docs/ARCHITECTURE.md](../ARCHITECTURE.md): primarily
`DEPENDS_ON` (service to service), `OWNED_BY`, `HAS_RELEASE`,
`IMPLEMENTED_IN`, `AFFECTS`, `FOUND_IN`, `OCCURRED_IN`, `IMPACTS`, and
`CAUSED_BY` when an incident has a known defect root cause. The full graph
contains 2,179 nodes and 3,052 edges.

### 3.2 Realism by construction

The generator does three things on purpose so the dataset is not a uniform
toy:

1. **Heavy-tailed dependency hubs.** Service dependencies are attached with a
   preferential-attachment process (probability proportional to current
   in-degree + 1). This produces a small number of services that everything
   depends on, mirroring real microservice ecosystems.
2. **Time-ordered events.** Releases for a service are time-stamped within a
   730-day window. Defects are dated *after* their release. Incidents are
   detected within 14 days of a release. This makes the time-respecting
   train/test split meaningful.
3. **Graph-aware incident propensity.** The probability that a release causes
   an incident is sampled from a logistic function of (z-scored) fan-in,
   criticality, lines changed, and defect count, with a stochastic noise
   term. The bias is tuned so roughly 22% of releases produce an incident.
   Crucially, **the only graph quantity in the propensity is `fan_in`** -
   other graph features (`blast_radius`, `pagerank`, `betweenness`,
   `fan_out`) are *not* used to generate the labels. The ML layer therefore
   has to do real work to extract their value; it is not handed the answer.

Incident severity follows a P1 / P2 / P3 / P4 mix of approximately
5% / 15% / 45% / 35%, matching the long-tailed shape typical in production
incident reviews. Observed counts in the released dataset: P1 = 9, P2 = 20,
P3 = 53, P4 = 42.

### 3.3 What this dataset is not

This dataset does not encode every real-world subtlety. It has no on-call
rotation, no test coverage, no feature-flag rollout state, no organizational
re-orgs, no seasonal pressure. It is a deliberately minimal substrate that is
*sufficient* to test the central hypothesis. Extending it is an obvious next
step (see section 7).

## 4. Method

### 4.1 Knowledge graph

The CSVs are loaded into a `networkx.DiGraph` by
[GraphBuilder.build_from_tables](../../src/opencybergraph/graph/builder.py).
Every node carries a `type` and its full property set; every edge carries a
`rel`. The choice of NetworkX over Neo4j is intentional for the reference
implementation: it removes installation friction, which is the single biggest
threat to reproducibility of an open-source research artifact. A Neo4j
backend behind the same interface is straightforward future work.

### 4.2 Features

One row per release. Features split into two named groups (so the ablation
can swap one group out cleanly):

**Graph features (5):** `fan_in`, `fan_out`, `betweenness` (betweenness
centrality on the service-dependency subgraph), `pagerank` (on the same
subgraph), `blast_radius` (count of services reachable from this one via
DEPENDS_ON within three hops).

**Tabular features (6):** `criticality_num` (low/medium/high/critical encoded
0..3), `lines_changed`, `defect_count` for the release, `team_velocity`
(sum of story points owned by the team), `prior_releases` (number of prior
releases of this service), `days_since_last_incident`.

**Target:** `incident_within_14d`, binary, 1 if the release has any incident
attributed to it within 14 days of `release_date`, else 0.

### 4.3 Train / test split

Sorted by `release_date`, the earliest 75% of releases (n = 330) form the
training set; the most recent 25% (n = 110) form the test set. This is a
strict time-respecting split: no future information leaks back into training,
mirroring the actual deployment setting where the model predicts whether a
release scheduled *next* will cause an incident based only on what was known
*before* it.

### 4.4 Models

Two off-the-shelf baselines, with default-ish but consistent hyperparameters:

- **Random Forest.** 300 trees, balanced class weight, `random_state=42`.
- **XGBoost.** 350 trees, max depth 4, learning rate 0.06, subsample 0.9.
  When XGBoost is not installed the pipeline transparently falls back to
  scikit-learn's `HistGradientBoostingClassifier` so the benchmark still
  runs on a clean install.

Neither is tuned. The point is the *delta* between two configurations of the
same model, not the absolute number.

## 5. Results

All numbers come from the time-respecting test split of 110 releases.

### 5.1 Headline model comparison (all features)

| Model | AUC | F1 |
|---|---|---|
| Random Forest | **0.835** | 0.642 |
| XGBoost | 0.787 | 0.543 |

Random Forest is the stronger baseline on this dataset.

### 5.2 Ablation: does the graph matter?

| Model | AUC with graph features | AUC tabular only | AUC lift |
|---|---|---|---|
| Random Forest | 0.835 | 0.814 | **+0.0205** |
| XGBoost | 0.787 | 0.774 | +0.0130 |

Both models gain AUC when the five graph features are added to the same
tabular base. This is the core finding: graph position adds predictive signal
beyond what the tabular features alone provide. The lift is modest because
the tabular baseline is already strong (lines changed and recent defects are
genuinely informative), but it is positive for both models on identical data
splits.

### 5.3 Feature importance

Top features by Random Forest impurity importance:

| Rank | Feature | Importance | Group |
|---|---|---|---|
| 1 | lines_changed | 0.232 | tabular |
| 2 | defect_count | 0.178 | tabular |
| 3 | criticality_num | 0.113 | tabular |
| 4 | **blast_radius** | **0.083** | graph |
| 5 | **pagerank** | **0.079** | graph |
| 6 | **fan_in** | **0.063** | graph |
| 7 | days_since_last_incident | 0.060 | tabular |
| 8 | prior_releases | 0.058 | tabular |
| 9 | team_velocity | 0.056 | tabular |
| 10 | fan_out | 0.044 | graph |
| 11 | betweenness | 0.035 | graph |

The graph features are not the dominant predictors, but three of them
(`blast_radius`, `pagerank`, `fan_in`) sit in the top six. Notably the model
gives non-trivial weight to `blast_radius` and `pagerank` even though the
*label-generating* process used only `fan_in`. The model is therefore not
just rediscovering the generator's own assumption; it is finding correlated
graph structure on its own.

The full chart with on-brand colouring is at [feature_importance.png](feature_importance.png).

### 5.4 Error analysis (qualitative)

Spot-checking the highest-risk releases in the dashboard, the dominant
false-positive pattern is large-change releases on high-fan-in services that
*happen* not to ship a defect. The model has no way to know a release went
through extra review. The dominant false-negative pattern is small-change
releases on low-fan-in services whose dependency one hop away happens to be
mid-failure already. A future iteration could attempt to encode
"neighbour-state" features (e.g. defect count on directly-depended-on
services in the last 14 days) which would partly close this gap.

## 6. Limitations

1. **The signal is partly self-fulfilling.** Because the label-generating
   process uses `fan_in`, any model that picks up `fan_in` is partly
   recovering planted signal. The ablation is still meaningful because all
   models in both conditions see `fan_in` only through the graph feature
   group, and the *delta* is measured on identical splits. But the absolute
   lift would be different on real data. The honest framing is: this paper
   tests whether graph position is *learnable as a feature* in this kind of
   pipeline, not whether it would necessarily lift a real production model
   by the same amount.
2. **Single dataset, single seed.** The benchmark numbers in section 5 are
   from one seed (42). They should be re-run across multiple seeds with
   confidence intervals before any quantitative claim is made beyond
   "positive lift exists."
3. **NetworkX-scale.** The whole pipeline runs in seconds on a laptop because
   the graph is small (~2.2k nodes). At 10x scale the betweenness centrality
   computation begins to dominate; production deployment would either
   pre-compute graph features on a Neo4j backend or switch to approximate
   centrality.
4. **No GNN baseline.** A graph neural network was an explicit stretch goal
   and is not included in this draft. It would meaningfully strengthen the
   methods section.

## 7. Future work

Concrete, ranked by expected value:

1. **Multi-seed benchmark with confidence intervals.** Trivial to run, makes
   every number in section 5 trustworthy.
2. **GNN baseline.** A small GraphSAGE or GAT classifier reading the same
   graph + features, trained on the same time split, would be a stronger
   "graph matters" claim than five hand-engineered features.
3. **Neighbour-state features.** "Defects in directly-depended-on services
   over the last 14 days" was the pattern in section 5.4. Adding it would
   close the most visible error class.
4. **Richer event ontology.** Pull request size, review depth, test coverage,
   on-call rotation, feature-flag state. None of these are in the current
   synthetic generator and all would change incident likelihood in obvious
   ways.
5. **Validation on a real, open dataset.** The eventual test is whether the
   same pipeline produces a similar lift on a public incident corpus
   (e.g. public post-mortems, GitHub-issue-derived incident timelines for
   open-source projects). This is the move from "demonstrably learnable on
   synthetic data" to "informative in the wild."

## 8. Conclusion

We presented Service Risk Analytics, an open-source pipeline that models a software
organization as a knowledge graph and tests whether graph position predicts
release-level incident risk. On a fully synthetic, reproducible dataset, two
baseline classifiers gain AUC when graph features are added to a tabular
baseline (Random Forest: 0.814 to 0.835; XGBoost: 0.774 to 0.787). The lift is
modest but consistent and the feature-importance ranking places three of the
five graph features in the top six. The repository ships the dataset
generator, the graph builder, the trained models, the FastAPI service, and an
interactive dashboard, so every number in this paper can be reproduced in
under ten minutes from a clean checkout.

---

## Appendix A: Reproducing every number in this paper

```bash
python scripts/run_all.py --seed 42
# 1. data/synthetic/*.csv
# 2. data/processed/features.csv
# 3. src/opencybergraph/ml/models/{RandomForest,XGBoost}.joblib + metrics.json
# 4. docs/papers/benchmark_results.md + feature_importance.png

uvicorn opencybergraph.api.main:app
# 5. live dashboard at http://127.0.0.1:8000/
pytest
# 6. 23 / 23 tests pass
```

## Appendix B: License and ethics

All code and data in this repository are released under the MIT licence. No
real organization's services, teams, defects, or incidents appear in the
dataset; every entity is generated in code from a random seed. The fabricated
service-name vocabulary is a closed set of generic technical nouns
(`auth-core`, `billing-api`, ...) chosen specifically so that no real company
or product is incidentally referenced.
