"""H1 in WSL2: prepare questions and request bodies, or score stored replies.

    prepare --run dev-2 --set dev                             # 20 questions for prompt and format work
    prepare --run run-1 --primary-hybrid hybrid_sentence      # the evaluation questions
    score   --run run-1

Between the two, scripts/h1_transport.ps1 (Windows) sends the requests.
"""

import argparse
import json
from pathlib import Path

from kotowake.v3.h1.runner import HYBRIDS, SETS, prepare, score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "score"))
    parser.add_argument("--run", required=True, help="directory name under data/v3/h1")
    parser.add_argument("--set", default="eval", choices=sorted(SETS))
    parser.add_argument("--primary-hybrid", default=None, choices=HYBRIDS,
                        help="the hybrid condition the judgement uses; required for the evaluation set")
    parser.add_argument("--result", default="result.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / "data/v3/h1" / args.run
    if args.stage == "prepare":
        if args.set == "eval" and args.primary_hybrid is None:
            parser.error("the evaluation set needs --primary-hybrid, fixed before any reply is seen")
        settings = prepare(root, output, args.set, args.primary_hybrid)
        print(f"{settings['questions']} questions prepared in {output}; requests {settings['requests']}")
    else:
        report = score(output, args.result)
        print(json.dumps({"oracle": report["oracle"], "judgement": report["judgement"],
                          "missing": report["missing"]}, ensure_ascii=False, indent=1))
        for model, entry in report["models"].items():
            for condition, summary in entry.items():
                print(model, condition, {key: summary[key] for key in (
                    "rows", "ideal", "wrong", "unnecessary_clarification", "incomplete")},
                      summary["ideal_by_surface"], summary["ideal_by_depth"],
                      f"{summary['cost']['seconds_per_question']:.1f}s/q",
                      summary.get("meaning", ""))
