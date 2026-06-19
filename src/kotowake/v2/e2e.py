"""End-to-end natural input CLI for KOTOWAKE v2.

Natural Japanese is accepted only after it has passed through:

natural input -> JIR candidate -> ranker/validator -> AST/logic/Trace -> renderer

If the parser reports omitted-argument holes, the result is not accepted as an
answer.  The CLI returns explicit clarification questions instead.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from typing import Any

from ..dialogue.questions import render_hole_questions
from ..nlp.converter import natural_to_jir_result
from ..nlp.holes import HoleProposal
from .pipeline import V2PipelineResult, run_jir_pipeline
from .ranker import Candidate, CandidateSet, RankingResult, rank_candidate_set


@dataclass(frozen=True)
class NaturalE2EResult:
    input: str
    accepted: bool
    answer: str
    selected_candidate_id: str = ""
    selected_jir: str = ""
    holes: tuple[dict[str, Any], ...] = ()
    ranking: RankingResult | None = None
    pipeline: V2PipelineResult | None = None
    error: str = ""

    def to_jsonable(self, *, top_k: int | None = None) -> dict[str, Any]:
        return {
            "input": self.input,
            "accepted": self.accepted,
            "answer": self.answer,
            "selected_candidate_id": self.selected_candidate_id,
            "selected_jir": self.selected_jir,
            "holes": list(self.holes),
            "ranking": (
                self.ranking.to_jsonable(top_k=top_k)
                if self.ranking is not None
                else None
            ),
            "pipeline": (
                self.pipeline.to_jsonable()
                if self.pipeline is not None
                else None
            ),
            "error": self.error,
        }


def run_natural_e2e(text: str) -> NaturalE2EResult:
    """Run the full natural-input path and return an auditable result."""
    try:
        conversion = natural_to_jir_result(text)
    except Exception as e:
        return NaturalE2EResult(
            input=text,
            accepted=False,
            answer=f"入力エラー:\n自然文をJIRへ変換できません: {e}",
            error=str(e),
        )

    holes = tuple(
        hole.to_jsonable() if hasattr(hole, "to_jsonable") else dict(hole)
        for hole in conversion.holes
    )
    candidate = Candidate(
        "rule-bridge",
        conversion.jir,
        metadata={"source": "rule_bridge", "holes": list(holes)},
    )
    ranking = rank_candidate_set(CandidateSet("natural-input", text, (candidate,)))
    best = ranking.best
    if best is None:
        return NaturalE2EResult(
            input=text,
            accepted=False,
            answer="入力エラー:\nJIR候補が生成されなかった。",
            holes=holes,
            ranking=ranking,
            error="no candidates",
        )

    try:
        pipeline = run_jir_pipeline(best.jir)
    except Exception as e:
        return NaturalE2EResult(
            input=text,
            accepted=False,
            answer=f"入力エラー:\nJIR候補を論理パイプラインへ通せません: {e}",
            selected_candidate_id=best.candidate_id,
            selected_jir=best.jir,
            holes=holes,
            ranking=ranking,
            error=str(e),
        )

    if holes:
        return NaturalE2EResult(
            input=text,
            accepted=False,
            answer=render_hole_questions(
                tuple(HoleProposal.from_jsonable(hole) for hole in holes)
            ),
            selected_candidate_id=best.candidate_id,
            selected_jir=best.jir,
            holes=holes,
            ranking=ranking,
            pipeline=pipeline,
            error="holes require clarification",
        )

    accepted = best.parse_ok and best.valid_ok and best.grounded and pipeline.grounded
    return NaturalE2EResult(
        input=text,
        accepted=accepted,
        answer=pipeline.answer,
        selected_candidate_id=best.candidate_id,
        selected_jir=best.jir,
        holes=holes,
        ranking=ranking,
        pipeline=pipeline,
        error="" if accepted else "; ".join(pipeline.grounding_errors),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run natural Japanese through the v2 JIR/logic/Trace pipeline"
    )
    parser.add_argument("--input", help="Natural Japanese input. stdin is used if omitted.")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--show-jir", action="store_true")
    args = parser.parse_args(argv)

    text = args.input if args.input is not None else sys.stdin.read()
    result = run_natural_e2e(text)

    if args.format == "json":
        print(json.dumps(result.to_jsonable(top_k=args.top_k), ensure_ascii=False, indent=2))
    else:
        if args.show_jir and result.selected_jir:
            print("JIR:")
            print(result.selected_jir)
            print()
        print(result.answer)

    return 0 if result.accepted else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
