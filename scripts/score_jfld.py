"""Score JFLD labels and KOTOWAKE outputs with the shared scorer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.v2.fld.adapter import load_adapted_jsonl
from kotowake.v2.fld.scorer import load_prediction_jsonl, score_common


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score JFLD labels, logic results, traces, and unsafe false positives")
    parser.add_argument("--gold", required=True, help="Adapted JFLD JSONL")
    parser.add_argument("--predictions", required=True, help="JSONL with id and label/jir/logic_result/trace")
    parser.add_argument("--output")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args(argv)

    report = score_common(load_adapted_jsonl(args.gold), load_prediction_jsonl(args.predictions))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report.to_jsonable(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(report.to_jsonable(), ensure_ascii=False, indent=2)
        if args.format == "json"
        else report.render()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
