# Benchmark Results - Service Risk Analytics

Target: does a release lead to an incident within 14 days? Time-respecting train/test split (no future leakage). Test set: 110 releases.

## Model comparison (all features)

| Model | AUC | F1 |
|---|---|---|
| RandomForest | 0.83 | 0.6 |
| XGBoost | 0.7938 | 0.5429 |

## Ablation: graph features vs tabular-only

| Model | AUC (graph) | AUC (tabular) | AUC lift |
|---|---|---|---|
| RandomForest | 0.83 | 0.8068 | +0.0232 |
| XGBoost | 0.7938 | 0.7769 | +0.0169 |

A positive lift is the core result: graph position (fan-in, blast radius, centrality) carries incident signal beyond the tabular features alone.

## Feature importance (RandomForest)

![feature importance](feature_importance.png)

| Feature | Importance | Group |
|---|---|---|
| lines_changed | 0.2313 | tabular |
| defect_count | 0.1787 | tabular |
| criticality_num | 0.1032 | tabular |
| blast_radius | 0.0794 | graph |
| pagerank | 0.0793 | graph |
| days_since_last_incident | 0.0648 | tabular |
| fan_in | 0.0629 | graph |
| team_velocity | 0.0611 | tabular |
| prior_releases | 0.0597 | tabular |
| fan_out | 0.047 | graph |
| betweenness | 0.0327 | graph |
