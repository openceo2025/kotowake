"""H1-B in WSL2: prepare request files, or score stored replies.

    prepare-dev     --run dev-2 --from data/v3/h1/run-1 --v2 b            # V2 on H1's questions
    prepare-dev     --run dev-3 --from data/v3/h1/run-1 --v2 c --reuse-view2 data/v3/h1b/dev-2
    prepare         --run run-1 --v2 c                                      # the evaluation set
    prepare-recheck --run run-1 --model gemma4-e4b-q4                       # version c, after the first pass
    score           --run run-1

Between the stages, scripts/h1_transport.ps1 (Windows) sends the requests.
"""

import argparse
import json
from pathlib import Path

from kotowake.v3.h1b.runner import ARMS, prepare, prepare_dev, prepare_recheck, score
from kotowake.v3.h1b.views import V2_VERSIONS


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare-dev", "prepare", "prepare-recheck", "score"))
    parser.add_argument("--run", required=True, help="directory name under data/v3/h1b")
    parser.add_argument("--from", dest="source", help="earlier run directory (prepare-dev)")
    parser.add_argument("--reuse-view2", help="development run whose identical V2 replies are reused")
    parser.add_argument("--v2", choices=V2_VERSIONS, help="V2 version")
    parser.add_argument("--model", help="model directory whose first pass decides the recheck")
    parser.add_argument("--result", default="result.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / "data/v3/h1b" / args.run
    if args.stage in ("prepare-dev", "prepare") and args.v2 is None:
        parser.error("--v2 is required")
    if args.stage == "prepare-dev":
        if args.source is None:
            parser.error("--from is required")
        settings = prepare_dev(root, output, root / args.source, args.v2,
                               None if args.reuse_view2 is None else root / args.reuse_view2)
        print(f"dev set from {args.source}: {settings['questions']} questions, requests {settings['requests']}")
    elif args.stage == "prepare":
        settings = prepare(root, output, args.v2)
        print(f"{settings['questions']} questions prepared in {output}; requests {settings['requests']}")
    elif args.stage == "prepare-recheck":
        if args.model is None:
            parser.error("--model is required")
        manifest = prepare_recheck(output, args.model)
        print(f"recheck requests for {manifest['lines']} lines where V2 disagreed with V1")
    else:
        report = score(output, args.result)
        print(json.dumps({"missing": report["missing"]}, ensure_ascii=False))
        for model, entry in report["models"].items():
            for arm in ARMS:
                summary = entry[arm]
                print(model, arm, {key: summary[key] for key in ("rows", "ideal", "wrong", "asked", "failed")},
                      summary["ideal_by_surface"], summary["ideal_by_depth"])
            print(model, "sentence->checked", entry["sentence_to_checked"])
            print(model, "open questions/lines", entry["checked_open_questions"], entry["checked_open_lines"],
                  "recheck", entry.get("recheck"))
            if entry.get("judgement"):
                print(model, "judgement", json.dumps(entry["judgement"], ensure_ascii=False))
                print(model, "S2 alone vs checked", entry["s2_alone_vs_checked"])
