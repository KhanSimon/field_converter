from __future__ import annotations

import argparse


def main():
    parser = argparse.ArgumentParser(description="Controlled root-refinement benchmark; inference only")
    parser.add_argument("stage", choices=("audit", "pilot", "fold", "report"))
    parser.add_argument("--fold", choices=("eng_fra", "fra_mor", "arg_cro"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "audit":
        from .audit import run
        run()
    elif args.stage == "pilot":
        from .pilot import run
        run(args.workers)
    elif args.stage == "fold":
        if args.fold is None:
            parser.error("--fold is required")
        from .campaign import run_fold
        run_fold(args.fold, args.workers)
    else:
        from .report import run
        run()


if __name__ == "__main__":
    main()
