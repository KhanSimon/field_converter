from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Matched MLP/TCN/Transformer comparison, offline compute nodes")
    parser.add_argument("stage", choices=("plan", "prepare", "search", "select", "final", "aggregate", "submit"))
    parser.add_argument("--manifest", type=Path, default=Path(os.environ.get("COMPARISON_MANIFEST", "configs/comparison/matched_v1.yaml")))
    parser.add_argument("--index", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.stage == "plan":
        from .plan import generate_plan
        generate_plan(args.manifest)
    elif args.stage == "prepare":
        from .prepare import prepare_comparison
        prepare_comparison(args.manifest)
    elif args.stage in {"search", "final"}:
        from .runtime import run_task
        index = args.index if args.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
        run_task(args.manifest, args.stage, index)
    elif args.stage == "select":
        from .runtime import select_architectures
        select_architectures(args.manifest)
    elif args.stage == "aggregate":
        from .aggregate import aggregate
        aggregate(args.manifest)
    else:
        from .submit import submit
        submit(args.manifest, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
