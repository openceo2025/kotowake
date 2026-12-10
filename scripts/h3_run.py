"""H3 in WSL2 (dialogue).

    prepare --run dev-2 [--set eval] [--read-version b]
    score   --run dev-2

scripts/h1_transport.ps1 sends the requests: -Conditions act,reason,read -Surfaces all.
"""

import argparse
import json
from pathlib import Path

from kotowake.v3.h3.reader import READ_VERSION, READ_VERSIONS
from kotowake.v3.h3.runner import ARMS, prepare, score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "score"))
    parser.add_argument("--run", required=True, help="directory name under data/v3/h3")
    parser.add_argument("--set", default="dev", choices=("dev", "eval"))
    parser.add_argument("--result", default="result.json")
    parser.add_argument("--read-version", default=READ_VERSION, choices=sorted(READ_VERSIONS))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / "data/v3/h3" / args.run
    if args.stage == "prepare":
        settings = prepare(root, output, args.set, args.read_version)
        print(f"{settings['dialogues']} dialogues, {settings['checkpoints']} checkpoints, {settings['lines']} lines")
    else:
        report = score(output, args.result)
        for model, entry in report["models"].items():
            for arm in (a for a in ARMS if a in entry):
                print(model, arm, {p: f"{v['right']}/{v['checkpoints']} (wrong {v['wrong_answer']}, ask {v['wrong_ask']}, fail {v['failed']})"
                                   for p, v in entry[arm].items()})
            print(model, "lines", entry["lines"])
            if entry.get("judgement"):
                print(model, "judgement", json.dumps({k: v for k, v in entry["judgement"].items() if k in ("decision", "compared_with", "gain_points")}))
