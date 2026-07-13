# Benchmark Results - Service Risk Analytics

Target: does a release lead to an incident within 14 days? Time-respecting train/test split (no future leakage). Test set: 110 releases.

## Model comparison (all features)

| Model | AUC | F1 |
|---|---|---|
| RandomForest | 0.8347 | 0.642 |
| XGBoost | 0.7867 | 0.5429 |

## Ablation: graph features vs tabular-only

| Model | AUC (graph) | AUC (tabular) | AUC lift |
|---|---|---|---|
| RandomForest | 0.8347 | 0.8142 | +0.0205 |
| XGBoost | 0.7867 | 0.7737 | +0.013 |

A positive lift is the core result: graph position (fan-in, blast radius, centrality) carries incident signal beyond the tabular features alone.

## Feature importance (RandomForest)

![feature importance](feature_importance.png)

| Feature | Importance | Group |
|---|---|---|
| lines_changed | 0.2317 | tabular |
| defect_count | 0.1782 | tabular |
| criticality_num | 0.1127 | tabular |
| blast_radius | 0.0831 | graph |
| pagerank | 0.0792 | graph |
| fan_in | 0.0626 | graph |
| days_since_last_incident | 0.0597 | tabular |
| prior_releases | 0.0577 | tabular |
| team_velocity | 0.0563 | tabular |
| fan_out | 0.0439 | graph |
| betweenness | 0.0349 | graph |
