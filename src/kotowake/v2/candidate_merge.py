"""Merge rule-bridge and model-generated JIR candidates for ranking."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from ..nlp.converter import natural_to_jir_result
from .dataset import V2Example, load_jsonl
from .ranker import Candidate, CandidateSet, load_candidate_sets


@dataclass(frozen=True)
class MergedCandidateSet:
    example_id: str
    input: str
    expected_jir: str
    candidates: tuple[Candidate, ...]

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "id": self.example_id,
            "input": self.input,
            "expected_jir": self.expected_jir,
            "candidates": [
                {
                    "id": candidate.candidate_id,
                    "jir": candidate.jir,
                    "model_score": candidate.model_score,
                    "metadata": dict(candidate.metadata),
                }
                for candidate in self.candidates
            ],
        }


def build_rule_bridge_candidate(example: V2Example) -> Candidate:
    try:
        result = natural_to_jir_result(example.input)
    except Exception as e:
        return Candidate(
            "rule-bridge",
            f"# rule_bridge_error: {e}",
            model_score=None,
            metadata={"source": "rule_bridge", "error": str(e), "holes": []},
        )
    return Candidate(
        "rule-bridge",
        result.jir,
        model_score=None,
        metadata={
            "source": "rule_bridge",
            "holes": [
                hole.to_jsonable() if hasattr(hole, "to_jsonable") else hole
                for hole in result.holes
            ],
        },
    )


def merge_candidate_sets(
    examples: Iterable[V2Example],
    model_candidate_sets: Iterable[CandidateSet] = (),
) -> tuple[MergedCandidateSet, ...]:
    model_by_id: dict[str, list[Candidate]] = {}
    for candidate_set in model_candidate_sets:
        model_by_id.setdefault(candidate_set.example_id, []).extend(candidate_set.candidates)

    merged: list[MergedCandidateSet] = []
    for example in examples:
        candidates = [build_rule_bridge_candidate(example)]
        candidates.extend(model_by_id.get(example.example_id, ()))
        merged.append(
            MergedCandidateSet(
                example.example_id,
                example.input,
                example.target_jir,
                tuple(_dedupe_candidates(candidates)),
            )
        )
    return tuple(merged)


def write_merged_candidate_sets(
    candidate_sets: Iterable[MergedCandidateSet],
    path: str | Path,
) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for candidate_set in candidate_sets:
            f.write(
                json.dumps(candidate_set.to_jsonable(), ensure_ascii=False, sort_keys=True)
                + "\n"
            )


def _dedupe_candidates(candidates: Iterable[Candidate]) -> tuple[Candidate, ...]:
    seen: set[tuple[str, str]] = set()
    result: list[Candidate] = []
    for candidate in candidates:
        key = (candidate.candidate_id, candidate.jir)
        if key in seen:
            continue
        seen.add(key)
        result.append(candidate)
    return tuple(result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge rule bridge and model JIR candidates")
    parser.add_argument("--data", required=True, help="v2 JSONL examples")
    parser.add_argument("--model-candidates", help="Optional ranker-compatible candidate JSONL")
    parser.add_argument("--output", required=True, help="Merged ranker-compatible JSONL")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args(argv)

    examples = load_jsonl(args.data)
    model_sets = (
        load_candidate_sets(args.model_candidates, examples)
        if args.model_candidates
        else ()
    )
    merged = merge_candidate_sets(examples, model_sets)
    write_merged_candidate_sets(merged, args.output)

    payload = {
        "total": len(merged),
        "candidates": sum(len(item.candidates) for item in merged),
        "output": args.output,
    }
    if args.format == "json":
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"total: {payload['total']}")
        print(f"candidates: {payload['candidates']}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
