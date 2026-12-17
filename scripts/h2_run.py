"""H2 in WSL2 (JFLD).

    prepare      --run dev-3 [--version 3]      # validation sample (development)
    prepare      --run test-1 --set test --open-test   # the public test, once
    prepare-read --run dev-1 --model gemma4-e4b-q4      # versions 1-3, after the vocabulary replies are stored
    prepare      --run check-4 --set check --exclude data/v3/h2/seen-validation.json   # fresh validation problems
    prepare-frames --run dev-4                          # version 4, then send -Conditions frame -Surfaces all
    prepare-retry  --run dev-4 --model gemma4-e4b-q4    # then send -Conditions reframe -Surfaces all
    score        --run dev-1

scripts/h1_transport.ps1 sends the requests (-Surfaces takes the JFLD configs).
"""

import argparse
import json
from pathlib import Path

from kotowake.v3.h2.reader import PROMPTS, READER_VERSION
from kotowake.v3.h2.runner import SETS, prepare, prepare_frames, prepare_read, prepare_retry, score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "prepare-read", "prepare-frames", "prepare-retry", "score"))
    parser.add_argument("--run", required=True, help="directory name under data/v3/h2")
    parser.add_argument("--set", default="dev", choices=sorted(SETS))
    parser.add_argument("--exclude", help="JSON file: config -> validation row numbers not to choose")
    parser.add_argument("--open-test", action="store_true", help="required to prepare the public test")
    parser.add_argument("--model")
    parser.add_argument("--result", default="result.json")
    parser.add_argument("--version", type=int, default=READER_VERSION, choices=sorted(PROMPTS))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / "data/v3/h2" / args.run
    if args.stage == "prepare":
        settings = prepare(root, output, args.set, allow_test=args.open_test, version=args.version,
                           exclude=json.loads(Path(args.exclude).read_text(encoding="utf-8")) if args.exclude else None)
        print(f"{settings['questions']} problems; requests {settings['requests']}; configs {settings['configs']}")
    elif args.stage == "prepare-read":
        manifest = prepare_read(output, args.model)
        print(f"read requests {manifest['requests']}; vocabulary unusable: {len(manifest['vocabulary_unusable'])}")
    elif args.stage == "prepare-frames":
        print(prepare_frames(output))
    elif args.stage == "prepare-retry":
        print(prepare_retry(output, args.model))
    else:
        report = score(output, args.result)
        for model, entry in report["models"].items():
            for arm, table in entry["summary"].items():
                print(model, arm, {c: f"{v['right']}/{v['rows']} (fail {v['failed']}, unsafe {v['unsafe_proved']}, "
                                      f"confident wrong {v['confident_wrong']})"
                                   for c, v in table.items()})
            print(model, "reading", entry["reading"], "hybrid failures", entry["hybrid_failures"])
            if "facts_dropped" in entry:
                print(model, "facts left out by the checks", entry["facts_dropped"])
