"""CLI entrypoint: generate the synthetic dataset (Phase 1).

Usage:
    python scripts/generate_dataset.py --seed 42
    python scripts/generate_dataset.py --seed 7 --services 60 --out data/synthetic

Why this exists: a single, no-arguments-needed command that produces the entire
dataset from nothing, deterministically. This is step 1 of the quickstart.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

# Make the package importable when running from a clean checkout (no install).
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

from opencybergraph import config  # noqa: E402
from opencybergraph.data_generation.generator import DatasetGenerator  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Generate the Service Risk Analytics dataset.")
    p.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    p.add_argument("--services", type=int, default=100)
    p.add_argument("--teams", type=int, default=15)
    p.add_argument("--stories", type=int, default=1000)
    p.add_argument("--defects", type=int, default=500)
    p.add_argument("--out", type=str, default=str(config.SYNTHETIC_DIR))
    args = p.parse_args()

    gen = DatasetGenerator(
        seed=args.seed,
        n_services=args.services,
        n_teams=args.teams,
        n_stories=args.stories,
        n_defects=args.defects,
    )
    tables = gen.generate_all()
    written = gen.to_csv(args.out, tables)

    print(f"Generated synthetic dataset (seed={args.seed}) -> {args.out}")
    for name, df in tables.items():
        print(f"  {name:13s} {len(df):5d} rows  ({written[name]})")
    print("All entities are fabricated; no real organization's data is used.")


if __name__ == "__main__":
    main()
