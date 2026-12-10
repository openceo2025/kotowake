"""H1-C in WSL2.

    prepare --run run-1 --target gemma4-e4b-q4+qwen3-8b-q4
    (send view2 with the new model, then: h1b_run.py prepare-recheck / score on data/v3/h1c/run-1)
    judge   --run run-1 --target gemma4-e4b-q4+qwen3-8b-q4
"""

import argparse
import json
from pathlib import Path

from kotowake.v3.h1b.runner import prepare_recheck, score
from kotowake.v3.h1c.runner import judge, prepare_cross


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "prepare-recheck", "score", "judge"))
    parser.add_argument("--run", required=True, help="directory name under data/v3/h1c")
    parser.add_argument("--target", required=True, help="response directory for the reused and new replies")
    parser.add_argument("--source", default="data/v3/h1b/run-1")
    parser.add_argument("--source-model", default="gemma4-e4b-q4")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / "data/v3/h1c" / args.run
    if args.stage == "prepare":
        settings = prepare_cross(root, output, root / args.source, args.source_model, args.target)
        print(f"cross run from {settings['source']} into {output}")
    elif args.stage == "prepare-recheck":
        print(prepare_recheck(output, args.target))
    elif args.stage == "score":
        report = score(output)
        entry = report["models"].get(args.target)
        print(json.dumps({"missing": report["missing"]}, ensure_ascii=False))
        if entry:
            for arm in ("sentence", "checked"):
                print(arm, {k: entry[arm][k] for k in ("ideal", "wrong", "asked", "failed")},
                      entry[arm]["ideal_by_surface"])
            print("recheck", entry["recheck"])
    else:
        cross = json.loads((output / "result.json").read_text(encoding="utf-8"))["models"][args.target]
        same = json.loads((root / args.source / "result.json").read_text(encoding="utf-8"))["models"][args.source_model]
        print(json.dumps(judge(cross, same), ensure_ascii=False, indent=1))
