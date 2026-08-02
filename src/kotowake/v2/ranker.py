"""Candidate parser/ranker for KOTOWAKE v2.

This module ranks JIR candidates produced by a neural parser, an LLM, or any
other upstream generator.  The ranker is deliberately deterministic: models
generate candidates, while this layer scores them through parser/validator,
logic execution, Trace grounding, and optional expected-AST comparison.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ..evaluation.logic_result import compare_logic_results, query_multiset
from ..evaluation.v2 import AstSlotScores, evaluate_jir_prediction
from .dataset import LogicResultRecord, V2Example, load_jsonl
from .pipeline import run_jir_pipeline


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    jir: str
    model_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CandidateSet:
    example_id: str
    input: str
    candidates: tuple[Candidate, ...]
    expected_jir: str = ""


@dataclass(frozen=True)
class RankerWeights:
    parse_ok: float = 100.0
    valid_ok: float = 150.0
    grounded: float = 100.0
    content_match: float = 1000.0
    logic_result_match: float = 400.0
    predicate_accuracy: float = 120.0
    role_f1: float = 240.0
    truth_value_accuracy: float = 160.0
    model_score: float = 1.0
    length_penalty: float = 0.001


@dataclass(frozen=True)
class RankedCandidate:
    candidate_id: str
    jir: str
    score: float
    rank: int
    parse_ok: bool
    valid_ok: bool
    grounded: bool
    content_match: bool = False
    logic_result_match: bool = False
    predicate_accuracy: float = 0.0
    role_f1: float = 0.0
    truth_value_accuracy: float = 0.0
    model_score: float | None = None
    error: str = ""
    validation_errors: tuple[str, ...] = ()
    grounding_errors: tuple[str, ...] = ()
    logic_result: LogicResultRecord = field(default_factory=LogicResultRecord)

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "jir": self.jir,
            "score": self.score,
            "rank": self.rank,
            "parse_ok": self.parse_ok,
            "valid_ok": self.valid_ok,
            "grounded": self.grounded,
            "content_match": self.content_match,
            "logic_result_match": self.logic_result_match,
            "predicate_accuracy": self.predicate_accuracy,
            "role_f1": self.role_f1,
            "truth_value_accuracy": self.truth_value_accuracy,
            "model_score": self.model_score,
            "error": self.error,
            "validation_errors": list(self.validation_errors),
            "grounding_errors": list(self.grounding_errors),
            "logic_result": self.logic_result.to_jsonable(),
        }


@dataclass(frozen=True)
class RankingResult:
    example_id: str
    input: str
    expected_jir: str
    ranked: tuple[RankedCandidate, ...]

    @property
    def best(self) -> RankedCandidate | None:
        return self.ranked[0] if self.ranked else None

    def to_jsonable(self, top_k: int | None = None) -> dict[str, Any]:
        ranked = self.ranked[:top_k] if top_k is not None else self.ranked
        best = self.best
        return {
            "id": self.example_id,
            "input": self.input,
            "expected_jir": self.expected_jir,
            "best_candidate_id": best.candidate_id if best else "",
            "best_jir": best.jir if best else "",
            "best_score": best.score if best else 0.0,
            "ranked": [candidate.to_jsonable() for candidate in ranked],
        }


@dataclass(frozen=True)
class RankingSummary:
    total: int
    top1_parse_ok: int
    top1_valid_ok: int
    top1_grounded: int
    top1_content_match: int
    top1_logic_result_match: int
    top1_role_f1: float
    # 質問を持つ例だけが logic 指標の分母になる。`total` で割ると、
    # 質問なしの例が「一致」として混ざって水増しされる。
    logic_applicable_count: int = 0

    def to_jsonable(self) -> dict[str, float | int]:
        return {
            "total": self.total,
            "logic_applicable_count": self.logic_applicable_count,
            "top1_parse_ok": self.top1_parse_ok,
            "top1_valid_ok": self.top1_valid_ok,
            "top1_grounded": self.top1_grounded,
            "top1_content_match": self.top1_content_match,
            "top1_logic_result_match": self.top1_logic_result_match,
            "top1_role_f1": self.top1_role_f1,
        }

    def render(self) -> str:
        total = max(self.total, 1)
        return "\n".join(
            [
                f"total: {self.total}",
                f"top1_parse_ok: {self.top1_parse_ok}/{self.total} ({self.top1_parse_ok / total:.1%})",
                f"top1_valid_ok: {self.top1_valid_ok}/{self.total} ({self.top1_valid_ok / total:.1%})",
                f"top1_grounded: {self.top1_grounded}/{self.total} ({self.top1_grounded / total:.1%})",
                f"top1_content_match: {self.top1_content_match}/{self.total} ({self.top1_content_match / total:.1%})",
                # 分母は applicable_count。質問なしの例は入れない。
                f"top1_logic_result_match: {self.top1_logic_result_match}"
                f"/{self.logic_applicable_count}"
                f" ({self.top1_logic_result_match / max(self.logic_applicable_count, 1):.1%})"
                f"  [applicable {self.logic_applicable_count}/{self.total}]",
                f"top1_role_f1: {self.top1_role_f1:.3f}",
            ]
        )


def rank_candidate_set(
    candidate_set: CandidateSet,
    weights: RankerWeights | None = None,
) -> RankingResult:
    weights = weights or RankerWeights()
    expected_logic = _expected_logic_result(candidate_set.expected_jir)
    scored = [
        _score_candidate(candidate, candidate_set.expected_jir, expected_logic, weights)
        for candidate in candidate_set.candidates
    ]
    # 並び替えは安定でなければならない。同点のとき、候補が渡された順序が
    # そのまま残る必要がある。規則層の候補を先頭に置く呼び出し側
    # （models/repair.build_candidates）が、同点なら規則層を採るという
    # 約束をこの安定性に賭けているからである。
    # NN は候補を足すだけで、規則層を押しのけてはならない。
    order = {item.candidate_id: index for index, item in enumerate(scored)}
    scored.sort(
        key=lambda item: (
            -item.score,
            -int(item.parse_ok),
            -int(item.valid_ok),
            -int(item.grounded),
            -(item.model_score if item.model_score is not None else float("-inf")),
            order[item.candidate_id],
        )
    )
    ranked = tuple(
        RankedCandidate(
            candidate_id=item.candidate_id,
            jir=item.jir,
            score=item.score,
            rank=index,
            parse_ok=item.parse_ok,
            valid_ok=item.valid_ok,
            grounded=item.grounded,
            content_match=item.content_match,
            logic_result_match=item.logic_result_match,
            predicate_accuracy=item.predicate_accuracy,
            role_f1=item.role_f1,
            truth_value_accuracy=item.truth_value_accuracy,
            model_score=item.model_score,
            error=item.error,
            validation_errors=item.validation_errors,
            grounding_errors=item.grounding_errors,
            logic_result=item.logic_result,
        )
        for index, item in enumerate(scored, start=1)
    )
    return RankingResult(
        candidate_set.example_id,
        candidate_set.input,
        candidate_set.expected_jir,
        ranked,
    )


def rank_candidate_sets(
    candidate_sets: Iterable[CandidateSet],
    weights: RankerWeights | None = None,
) -> tuple[RankingSummary, tuple[RankingResult, ...]]:
    results = tuple(rank_candidate_set(item, weights) for item in candidate_sets)
    return summarize_rankings(results), results


def summarize_rankings(results: Iterable[RankingResult]) -> RankingSummary:
    items = tuple(results)
    best = tuple(item.best for item in items if item.best is not None)
    total = len(items)
    # 質問を持つ例だけを logic 指標の分母にする。gold に質問が無ければ
    # 論理結果は持ちようがなく、それを「一致」に数えると水増しになる。
    applicable = sum(
        1
        for item in items
        if item.expected_jir and _expected_logic_result(item.expected_jir) is not None
        and query_multiset(_expected_logic_result(item.expected_jir))
    )
    return RankingSummary(
        total=total,
        top1_parse_ok=sum(item.parse_ok for item in best),
        top1_valid_ok=sum(item.valid_ok for item in best),
        top1_grounded=sum(item.grounded for item in best),
        top1_content_match=sum(item.content_match for item in best),
        top1_logic_result_match=sum(item.logic_result_match for item in best),
        top1_role_f1=(
            sum(item.role_f1 for item in best) / total if total else 0.0
        ),
        logic_applicable_count=applicable,
    )


def load_candidate_sets(
    path: str | Path,
    examples: Iterable[V2Example] = (),
) -> tuple[CandidateSet, ...]:
    example_by_id = {example.example_id: example for example in examples}
    grouped: dict[str, dict[str, Any]] = {}

    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            for candidate_set in _sets_from_row(obj, line_no, example_by_id):
                bucket = grouped.setdefault(
                    candidate_set.example_id,
                    {
                        "input": candidate_set.input,
                        "expected_jir": candidate_set.expected_jir,
                        "candidates": [],
                    },
                )
                if candidate_set.input:
                    bucket["input"] = candidate_set.input
                if candidate_set.expected_jir:
                    bucket["expected_jir"] = candidate_set.expected_jir
                bucket["candidates"].extend(candidate_set.candidates)

    return tuple(
        CandidateSet(
            example_id,
            str(data.get("input", "")),
            tuple(data.get("candidates", ())),
            str(data.get("expected_jir", "")),
        )
        for example_id, data in grouped.items()
    )


def write_rankings_jsonl(
    results: Iterable[RankingResult],
    path: str | Path,
    *,
    top_k: int | None = None,
) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for result in results:
            f.write(
                json.dumps(result.to_jsonable(top_k=top_k), ensure_ascii=False, sort_keys=True)
                + "\n"
            )


def _score_candidate(
    candidate: Candidate,
    expected_jir: str,
    expected_logic: LogicResultRecord | None,
    weights: RankerWeights,
) -> RankedCandidate:
    pipeline_result = None
    try:
        pipeline_result = run_jir_pipeline(candidate.jir)
        parse_ok = pipeline_result.parse_ok
        valid_ok = pipeline_result.valid_ok
        grounded = pipeline_result.grounded
        validation_errors = pipeline_result.validation_errors
        grounding_errors = pipeline_result.grounding_errors
        logic_result = pipeline_result.logic_result
        rendered_jir = pipeline_result.input_jir
        error = ""
    except Exception as e:
        parse_ok = False
        valid_ok = False
        grounded = False
        validation_errors = ()
        grounding_errors = ()
        logic_result = LogicResultRecord()
        rendered_jir = candidate.jir
        error = str(e)

    slot_scores = _slot_scores(expected_jir, candidate.jir)
    # 論理結果は**意味で**比べる。`to_jsonable()` の等値比較は `query_id` を
    # 含むので、同じ結論でも採番が違えば不一致になる（Q1 対 Q2）。
    # 採番は論理の内容ではない。harness と同じ関数を使う。
    logic_result_match = (
        expected_logic is not None
        and compare_logic_results(expected_logic, logic_result).match
    )

    score = 0.0
    score += weights.parse_ok if parse_ok else 0.0
    score += weights.valid_ok if valid_ok else 0.0
    score += weights.grounded if grounded else 0.0
    score += weights.content_match if slot_scores.content_match else 0.0
    score += weights.logic_result_match if logic_result_match else 0.0
    score += weights.predicate_accuracy * slot_scores.predicate_accuracy
    score += weights.role_f1 * slot_scores.role_f1
    score += weights.truth_value_accuracy * slot_scores.truth_value_accuracy
    if candidate.model_score is not None:
        score += weights.model_score * candidate.model_score
    score -= weights.length_penalty * len(rendered_jir)

    return RankedCandidate(
        candidate_id=candidate.candidate_id,
        jir=rendered_jir,
        score=round(score, 6),
        rank=0,
        parse_ok=parse_ok,
        valid_ok=valid_ok,
        grounded=grounded,
        content_match=slot_scores.content_match,
        logic_result_match=logic_result_match,
        predicate_accuracy=slot_scores.predicate_accuracy,
        role_f1=slot_scores.role_f1,
        truth_value_accuracy=slot_scores.truth_value_accuracy,
        model_score=candidate.model_score,
        error=error or slot_scores.error,
        validation_errors=validation_errors,
        grounding_errors=grounding_errors,
        logic_result=logic_result,
    )


def _slot_scores(expected_jir: str, candidate_jir: str) -> AstSlotScores:
    if not expected_jir:
        return AstSlotScores(
            parse_ok=False,
            valid_ok=False,
            content_match=False,
            predicate_accuracy=0.0,
            role_f1=0.0,
            truth_value_accuracy=0.0,
            expected_literals=0,
            predicted_literals=0,
        )
    return evaluate_jir_prediction(expected_jir, candidate_jir)


def _expected_logic_result(expected_jir: str) -> LogicResultRecord | None:
    if not expected_jir:
        return None
    try:
        return run_jir_pipeline(expected_jir).logic_result
    except Exception:
        return None


def _sets_from_row(
    obj: dict[str, Any],
    line_no: int,
    example_by_id: dict[str, V2Example],
) -> tuple[CandidateSet, ...]:
    example_id = str(obj.get("id") or obj.get("example_id") or f"row-{line_no}")
    example = example_by_id.get(example_id)
    natural = str(obj.get("input") or obj.get("natural") or (example.input if example else ""))
    expected_jir = str(
        obj.get("expected_jir")
        or obj.get("expected")
        or (example.target_jir if example else "")
    )

    if isinstance(obj.get("candidates"), list):
        candidates = tuple(
            _candidate_from_obj(item, f"c{index}", fallback_prefix=example_id)
            for index, item in enumerate(obj["candidates"], start=1)
        )
        return (CandidateSet(example_id, natural, candidates, expected_jir),)

    candidate_jir = _candidate_jir_from_obj(obj)
    candidate_id = str(obj.get("candidate_id") or obj.get("candidate") or "c1")
    candidate = Candidate(
        candidate_id,
        candidate_jir,
        _model_score_from_obj(obj),
        dict(obj.get("metadata", {})),
    )
    return (CandidateSet(example_id, natural, (candidate,), expected_jir),)


def _candidate_from_obj(
    obj: Any,
    fallback_id: str,
    *,
    fallback_prefix: str,
) -> Candidate:
    if isinstance(obj, str):
        return Candidate(fallback_id, obj)
    if not isinstance(obj, dict):
        raise ValueError(f"{fallback_prefix}: candidate is not an object or string")
    candidate_id = str(obj.get("id") or obj.get("candidate_id") or fallback_id)
    return Candidate(
        candidate_id,
        _candidate_jir_from_obj(obj),
        _model_score_from_obj(obj),
        dict(obj.get("metadata", {})),
    )


def _candidate_jir_from_obj(obj: dict[str, Any]) -> str:
    jir = (
        obj.get("predicted_jir")
        or obj.get("candidate_jir")
        or obj.get("jir")
        or obj.get("target_jir")
    )
    if not jir:
        raise ValueError("candidate row has no predicted_jir/candidate_jir/jir/target_jir")
    return str(jir)


def _model_score_from_obj(obj: dict[str, Any]) -> float | None:
    value = obj.get("model_score", obj.get("logprob", obj.get("score")))
    if value is None or value == "":
        return None
    return float(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rank KOTOWAKE v2 JIR candidates")
    parser.add_argument("--candidates", required=True, help="Candidate JSONL")
    parser.add_argument("--data", help="Optional v2 JSONL with expected examples")
    parser.add_argument("--output", help="Write ranked JSONL")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--show", type=int, default=5)
    parser.add_argument("--fail-under-top1-content", type=float, default=None)
    parser.add_argument("--fail-under-top1-valid", type=float, default=None)
    args = parser.parse_args(argv)

    examples = load_jsonl(args.data) if args.data else ()
    candidate_sets = load_candidate_sets(args.candidates, examples)
    summary, results = rank_candidate_sets(candidate_sets)

    if args.output:
        write_rankings_jsonl(results, args.output, top_k=args.top_k)

    if args.format == "json":
        print(
            json.dumps(
                {
                    "summary": summary.to_jsonable(),
                    "items": [result.to_jsonable(top_k=args.top_k) for result in results],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(summary.render())
        shown = 0
        for result in results:
            if shown >= args.show:
                break
            shown += 1
            best = result.best
            print()
            print(f"--- {result.example_id} ---")
            if best is None:
                print("best: none")
            else:
                print(
                    "best: "
                    f"{best.candidate_id} "
                    f"score={best.score:.3f} "
                    f"parse={best.parse_ok} "
                    f"valid={best.valid_ok} "
                    f"grounded={best.grounded} "
                    f"content={best.content_match}"
                )

    total = max(summary.total, 1)
    content_rate = summary.top1_content_match / total
    valid_rate = summary.top1_valid_ok / total
    if (
        args.fail_under_top1_content is not None
        and content_rate < args.fail_under_top1_content
    ):
        return 1
    if args.fail_under_top1_valid is not None and valid_rate < args.fail_under_top1_valid:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
