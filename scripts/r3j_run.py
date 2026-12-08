"""Run or re-score the exploratory R3-J slot-binding experiment (train/dev_tune only)."""

import argparse
from pathlib import Path

from kotowake.v3.r3j.runner import ARMS, SEEDS, run, score_run, summary_lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="run-1", help="directory name under data/v3/r3j")
    parser.add_argument("--arms", nargs="*", default=None, choices=sorted(ARMS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--score-only", default=None, metavar="RESULT_NAME",
                        help="re-score saved predictions into a new result file")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / "data/v3/r3j" / args.run
    if args.score_only:
        report = score_run(root, output, arms=args.arms, seeds=args.seeds,
                           result_name=args.score_only)
    else:
        report = run(root, output, arms=args.arms, seeds=args.seeds)
    print("\n".join(summary_lines(report)))
