"""Evaluation, ablation, and the benchmark report (Phase 3 / research output).

Why this exists: a benchmark table alone is a class assignment. The artifact
that makes this a *research* project is the ablation: train identical models
with and without the graph features and measure how much AUC/F1 drop when the
graph signal is removed. That delta is the headline result of the paper.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402

from .. import config  # noqa: E402
from ..graph.builder import GraphBuilder  # noqa: E402
from . import features as F  # noqa: E402
from .train import build_models  # noqa: E402

PAPERS_DIR = config.REPO_ROOT / "docs" / "papers"


def _load_or_build_features() -> pd.DataFrame:
    path = config.PROCESSED_DIR / "features.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["release_date"])
    g = GraphBuilder().build()
    return F.build_feature_matrix(g)


def _auc(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")


def run_benchmark() -> dict:
    """Train each model with graph features and tabular-only; return results."""
    df = _load_or_build_features()
    train_df, test_df = F.time_split(df)

    results: dict = {"with_graph": {}, "tabular_only": {}, "n_test": len(test_df)}
    for use_graph, key in [(True, "with_graph"), (False, "tabular_only")]:
        X_tr, y_tr = F.matrix(train_df, use_graph=use_graph)
        X_te, y_te = F.matrix(test_df, use_graph=use_graph)
        for name, model in build_models().items():
            model.fit(X_tr, y_tr)
            proba = model.predict_proba(X_te)[:, 1]
            preds = (proba >= 0.5).astype(int)
            results[key][name] = {
                "auc": round(_auc(y_te, proba), 4),
                "f1": round(float(f1_score(y_te, preds, zero_division=0)), 4),
            }
    return results


def feature_importance_plot(out_path: Path) -> dict[str, float]:
    """Train RandomForest on full features and save an importance bar chart."""
    df = _load_or_build_features()
    train_df, _ = F.time_split(df)
    X, y = F.matrix(train_df, use_graph=True)
    cols = F.feature_columns(use_graph=True)
    rf = build_models()["RandomForest"]
    rf.fit(X, y)
    importances = dict(zip(cols, rf.feature_importances_))
    order = sorted(importances, key=importances.get)
    vals = [importances[c] for c in order]

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=130)
    # On-brand: amber bars on near-black, matching the dashboard palette.
    fig.patch.set_facecolor("#0a0b0d")
    ax.set_facecolor("#0a0b0d")
    is_graph = [c in F.GRAPH_FEATURES for c in order]
    colors = ["#22e26b" if gf else "#5b5b5b" for gf in is_graph]
    ax.barh(order, vals, color=colors)
    ax.set_title("Feature importance (green = graph feature)", color="#f4f4f5")
    ax.tick_params(colors="#a1a1aa")
    for spine in ax.spines.values():
        spine.set_color("#27272a")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return importances


def write_report(results: dict, importances: dict[str, float]) -> Path:
    """Write the markdown benchmark + ablation report."""
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    out = PAPERS_DIR / "benchmark_results.md"

    lines: list[str] = []
    lines.append("# Benchmark Results - Service Risk Analytics\n")
    lines.append(
        "Target: does a release lead to an incident within "
        f"{config.INCIDENT_WINDOW_DAYS} days? "
        "Time-respecting train/test split (no future leakage). "
        f"Test set: {results['n_test']} releases.\n"
    )

    lines.append("## Model comparison (all features)\n")
    lines.append("| Model | AUC | F1 |")
    lines.append("|---|---|---|")
    for name, m in results["with_graph"].items():
        lines.append(f"| {name} | {m['auc']} | {m['f1']} |")
    lines.append("")

    lines.append("## Ablation: graph features vs tabular-only\n")
    lines.append("| Model | AUC (graph) | AUC (tabular) | AUC lift |")
    lines.append("|---|---|---|---|")
    for name in results["with_graph"]:
        a = results["with_graph"][name]["auc"]
        b = results["tabular_only"][name]["auc"]
        lift = round((a or 0) - (b or 0), 4)
        lines.append(f"| {name} | {a} | {b} | {lift:+} |")
    lines.append("")
    lines.append(
        "A positive lift is the core result: graph position (fan-in, blast "
        "radius, centrality) carries incident signal beyond the tabular "
        "features alone.\n"
    )

    lines.append("## Feature importance (RandomForest)\n")
    lines.append("![feature importance](feature_importance.png)\n")
    lines.append("| Feature | Importance | Group |")
    lines.append("|---|---|---|")
    for feat in sorted(importances, key=importances.get, reverse=True):
        group = "graph" if feat in F.GRAPH_FEATURES else "tabular"
        lines.append(f"| {feat} | {round(importances[feat], 4)} | {group} |")
    lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    config.ensure_dirs()
    results = run_benchmark()
    importances = feature_importance_plot(PAPERS_DIR / "feature_importance.png")
    out = write_report(results, importances)
    print("Benchmark + ablation complete.")
    for name in results["with_graph"]:
        a = results["with_graph"][name]["auc"]
        b = results["tabular_only"][name]["auc"]
        lift = round((a or 0) - (b or 0), 4)
        print(f"  {name:22s} AUC graph={a}  tabular={b}  lift={lift:+}")
    print(f"Report: {out}")


if __name__ == "__main__":
    main()
