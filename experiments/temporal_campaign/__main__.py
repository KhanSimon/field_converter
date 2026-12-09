from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated temporal root refinement campaign")
    parser.add_argument("stage", choices=("plan", "prepare", "pilot-a", "select-a", "pilot-b", "select-b",
                                         "pilot-c", "select-c", "pilot-d", "select", "final", "aggregate", "milestone", "submit"))
    parser.add_argument("--manifest", type=Path, default=Path(os.environ.get("TEMPORAL_CAMPAIGN_MANIFEST", "configs/temporal_campaign/improvements_v1.yaml")))
    parser.add_argument("--index", type=int)
    parser.add_argument("--phase", choices=("pilot-a", "pilot-b", "pilot-c", "pilot-d", "final"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.stage == "plan":
        from .plan import generate_plan
        result = generate_plan(args.manifest)
        print(json.dumps({key: result[key] for key in ("campaign_name", "phase_counts", "training_cap_gpu_hours", "slurm_allocation_bound_gpu_hours", "code_root")}, indent=2))
    elif args.stage == "prepare":
        from .prepare import prepare_comparison
        prepare_comparison(args.manifest)
    elif args.stage in {"pilot-a", "pilot-b", "pilot-c", "pilot-d", "final"}:
        from .runtime import run_task
        index = args.index if args.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
        run_task(args.manifest, args.stage, index, device_override=args.device)
    elif args.stage in {"select-a", "select-b", "select-c", "select"}:
        from .runtime import select_candidates
        select_candidates(args.manifest, args.stage)
    elif args.stage == "aggregate":
        from .aggregate import aggregate
        aggregate(args.manifest)
    elif args.stage == "milestone":
        from .runtime import check_milestone
        if not args.phase:
            parser.error("milestone requires --phase")
        check_milestone(args.manifest, args.phase)
    else:
        from .submit import submit_campaign
        submit_campaign(args.manifest, dry_run=args.dry_run, resume=args.resume)


if __name__ == "__main__":
    main()
