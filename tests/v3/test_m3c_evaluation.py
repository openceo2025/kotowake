"""Gate measurement for M3-C, and proof that the gates can fail."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from kotowake.v3.japanese.corpus import SPLITS, canonical_corpus_bytes, load_rows
from kotowake.v3.japanese.evaluation import Ratio, evaluate, evaluate_split, split_overlap

FIXTURES = Path(__file__).parent / "fixtures" / "m3c"


def rows() -> tuple[dict[str, object], ...]:
    return load_rows((FIXTURES / "examples.jsonl").read_bytes())


def canonical_fixture(name: str) -> bytes:
    return canonical_corpus_bytes((FIXTURES / name).read_bytes())


def test_every_pinned_gate_reaches_one_hundred_percent() -> None:
    report = evaluate(rows())
    assert report.failures == ()
    assert report.gates_pass
    assert report.generation_success.is_perfect
    assert report.candidate_validity.is_perfect
    assert report.element_grounding.is_perfect
    assert report.oracle_at_k.is_perfect
    assert report.role_swap_separation.is_perfect
    assert report.permutation_match.is_perfect
    assert report.negation_polarity.is_perfect
    assert report.ordered_path_preservation.is_perfect
    assert report.anaphora_outcome.is_perfect
    assert report.expected_outcome.is_perfect


def test_denominators_match_the_corpus() -> None:
    table = rows()
    report = evaluate(table)
    assert report.generation_success.denominator == len(table)
    assert report.oracle_at_k.denominator == len(table)
    assert report.expected_outcome.denominator == len(table)
    counts: dict[str, int] = {}
    for row in table:
        counts[str(row["phenomenon"])] = counts.get(str(row["phenomenon"]), 0) + 1
    assert report.role_swap_separation.denominator == counts["role_swap"]
    assert report.negation_polarity.denominator == counts["negation"]
    assert report.ordered_path_preservation.denominator == (
        counts["possession_path"] + counts["relative_clause"]
    )
    assert report.anaphora_outcome.denominator == (
        counts["anaphora_unresolved"] + counts["anaphora_multiple"]
    )
    assert report.candidate_validity.denominator >= len(table)
    assert report.element_grounding.denominator >= len(table)


def test_dev_splits_carry_no_leakage_and_still_pass() -> None:
    table = rows()
    assert split_overlap(table).is_clean
    for split in SPLITS:
        part = evaluate_split(table, split)
        assert part.failures == ()
        assert part.oracle_at_k.is_perfect
        assert part.element_grounding.is_perfect
        assert part.expected_outcome.is_perfect


def test_report_lines_name_every_gate() -> None:
    lines = evaluate(rows()).as_lines()
    assert len(lines) == 11
    joined = "\n".join(lines)
    for name in ("oracle@4", "role-swap", "negation", "ordered-path", "anaphora", "overlap"):
        assert name in joined


def test_ratio_reports_an_empty_denominator_without_dividing() -> None:
    empty = Ratio(0, 0)
    assert empty.value == 0.0
    assert not empty.is_perfect
    assert str(empty).startswith("0/0")


def test_an_unreachable_gold_makes_oracle_fail() -> None:
    table = [copy.deepcopy(row) for row in rows()]
    table[0]["accepted_gold_graphs"] = [
        {"graph": table[0]["accepted_gold_graphs"][0]["graph"], "meaning_graph_sha256": "0" * 64}
    ]
    report = evaluate(tuple(table))
    assert not report.gates_pass
    assert not report.oracle_at_k.is_perfect
    assert any("no accepted gold graph is reachable" in item for item in report.failures)


def test_a_control_graph_that_is_produced_makes_separation_fail() -> None:
    table = [copy.deepcopy(row) for row in rows()]
    changed = False
    for row in table:
        if row["phenomenon"] == "role_swap":
            row["control_graph_sha256"] = row["accepted_gold_graphs"][0]["meaning_graph_sha256"]
            changed = True
            break
    assert changed
    report = evaluate(tuple(table))
    assert not report.role_swap_separation.is_perfect
    assert any("role-swap separation failed" in item for item in report.failures)


def test_a_wrong_expected_outcome_is_reported() -> None:
    table = [copy.deepcopy(row) for row in rows()]
    for row in table:
        if row["phenomenon"] == "particle_permutation":
            row["expected_outcome"] = "two_readings_tied"
            break
    report = evaluate(tuple(table))
    assert not report.expected_outcome.is_perfect
    assert any("expected two_readings_tied" in item for item in report.failures)


def test_an_unsegmentable_row_is_a_generation_failure() -> None:
    table = [copy.deepcopy(row) for row in rows()]
    table[0]["utterances"] = ["太郎が犬を見た"]
    report = evaluate(tuple(table))
    assert not report.generation_success.is_perfect
    assert any("generation failed" in item for item in report.failures)


def test_split_overlap_detects_a_leaked_family() -> None:
    table = [copy.deepcopy(row) for row in rows()]
    train = next(row for row in table if row["split"] == "train")
    leaked = next(row for row in table if row["split"] == "dev_eval")
    leaked["semantic_family_id"] = train["semantic_family_id"]
    overlap = split_overlap(tuple(table))
    assert not overlap.is_clean
    assert overlap.semantic_family_id > 0


def test_committed_corpus_is_the_one_being_measured() -> None:
    raw = canonical_fixture("examples.jsonl")
    manifest = json.loads(canonical_fixture("manifest.json").decode("utf-8"))
    assert manifest["row_count"] == len(raw.rstrip(b"\n").split(b"\n"))
