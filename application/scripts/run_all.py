"""One-command pipeline: generate -> build graph -> train -> evaluate.

Usage:
    python scripts/run_all.py --seed 42

Why this exists: the "clone and see results in under 10 minutes" promise. It
runs every offline stage in order, then prints how to launch the API +
dashboard.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

from opencybergraph import config  # noqa: E402
from opencybergraph.data_generation.generator import DatasetGenerator  # noqa: E402
from opencybergraph.graph.builder import GraphBuilder  # noqa: E402
from opencybergraph.ml import evaluate as Eval  # noqa: E402
from opencybergraph.ml import train as Train  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Run the full Service Risk Analytics pipeline.")
    p.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    args = p.parse_args()

    config.ensure_dirs()

    print("[1/4] Generating synthetic dataset...")
    gen = DatasetGenerator(seed=args.seed)
    gen.to_csv(config.SYNTHETIC_DIR)

    print("[2/4] Building knowledge graph...")
    g = GraphBuilder().build()
    print(f"      {g.number_of_nodes()} nodes / {g.number_of_edges()} edges")

    print("[3/4] Training models (time-respecting split)...")
    metrics = Train.train_and_save(seed=args.seed)
    for name, m in metrics["models"].items():
        print(f"      {name:22s} AUC={m['auc']} F1={m['f1']}")

    print("[4/4] Running ablation + writing benchmark report...")
    results = Eval.run_benchmark()
    importances = Eval.feature_importance_plot(
        Eval.PAPERS_DIR / "feature_importance.png"
    )
    out = Eval.write_report(results, importances)
    print(f"      report: {out}")

    print("\nDone. Next:")
    print("  uvicorn opencybergraph.api.main:app --reload   # API + dashboard")
    print("  then open http://127.0.0.1:8000/")


if __name__ == "__main__":
    main()
