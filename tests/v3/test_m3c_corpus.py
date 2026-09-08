"""Custody, determinism, and family-identity tests for the M3-C corpus."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kotowake.v3.core.types import Binding, Literal, Polarity, RoleId

from kotowake.v3.semantics import MeaningGraph

from kotowake.v3.japanese.corpus import (
    CORPUS_SPECS,
    MAXIMUM_FAMILY_SYMBOLS,
    REQUIRED_FIELDS,
    SCHEMA_VERSION,
    SPLITS,
    CorpusError,
    QuarantineError,
    build_rows,
    canonical_corpus_bytes,
    corpus_bytes,
    load_rows,
    manifest_bytes,
    normalize_input,
    semantic_family_id,
)
from kotowake.v3.japanese.corpus import _atom
from kotowake.v3.japanese.registry import constant, registry_sha256

FIXTURES = Path(__file__).parent / "fixtures" / "m3c"


def committed_corpus() -> bytes:
    return canonical_corpus_bytes((FIXTURES / "examples.jsonl").read_bytes())


def committed_manifest() -> dict[str, object]:
    return json.loads(
        canonical_corpus_bytes((FIXTURES / "manifest.json").read_bytes()).decode("utf-8")
    )


def rows() -> tuple[dict[str, object], ...]:
    return load_rows(committed_corpus())


def hand_literal(subject: str, recipient: str, theme: str) -> Literal:
    return Literal(
        _atom(
            "渡す",
            {"主体": constant(subject), "相手": constant(recipient), "対象": constant(theme)},
        ),
        Polarity.POSITIVE,
    )


def test_generation_is_deterministic_and_matches_the_committed_corpus() -> None:
    generated = build_rows()
    assert corpus_bytes(generated) == committed_corpus()
    assert corpus_bytes(build_rows()) == corpus_bytes(generated)
    assert manifest_bytes(generated) == canonical_corpus_bytes(
        (FIXTURES / "manifest.json").read_bytes()
    )


def test_manifest_pins_the_registry_and_the_corpus_digest() -> None:
    import hashlib

    manifest = committed_manifest()
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["semantic_registry_sha256"] == registry_sha256()
    assert manifest["examples_sha256"] == hashlib.sha256(committed_corpus()).hexdigest()
    assert manifest["row_count"] == len(rows())
    assert sum(manifest["split_counts"].values()) == manifest["row_count"]
    assert sum(manifest["phenomenon_counts"].values()) == manifest["row_count"]


def test_every_row_carries_the_contract_fields_and_stays_unapproved() -> None:
    for row in rows():
        assert REQUIRED_FIELDS <= set(row)
        assert row["schema_version"] == SCHEMA_VERSION
        assert row["source_kind"] == "synthetic_template"
        assert row["review_status"] == "pending_independent_review"
        assert row["review_method"] == "generator_ground_truth"
        assert row["split"] in SPLITS
        assert len(row["utterances"]) == 1
        assert row["utterances"][0].strip()
        assert row["accepted_gold_graphs"]
        assert len(row["gold_source_spans"]) == len(row["accepted_gold_graphs"])


def test_every_pinned_phenomenon_is_represented() -> None:
    present = {str(row["phenomenon"]) for row in rows()}
    assert present == {
        "particle_permutation",
        "role_swap",
        "negation",
        "possession_path",
        "relative_clause",
        "particle_ambiguity",
        "topic_ambiguity",
        "truth_query",
        "filler_query",
        "anaphora_unresolved",
        "anaphora_multiple",
    }
    assert {spec.phenomenon for spec in CORPUS_SPECS} == present


def test_each_split_is_non_empty_and_whole_roots_stay_together() -> None:
    table = rows()
    for split in SPLITS:
        assert any(row["split"] == split for row in table)
    by_root: dict[str, set[str]] = {}
    for row in table:
        by_root.setdefault(str(row["root_example_id"]), set()).add(str(row["split"]))
    assert all(len(splits) == 1 for splits in by_root.values())


def test_gold_source_spans_select_real_substrings() -> None:
    for row in rows():
        utterance = str(row["utterances"][0])
        for spans in row["gold_source_spans"]:
            assert spans
            for span in spans:
                assert 0 <= span["start"] < span["end"] <= len(utterance)
                assert utterance[span["start"] : span["end"]].strip()
                assert span["utterance_index"] == 0


def test_semantic_family_is_invariant_under_a_bijective_rename() -> None:
    base = MeaningGraph((hand_literal("太郎", "花子", "本"),), (), (), None)
    renamed = MeaningGraph((hand_literal("次郎", "太郎", "資料"),), (), (), None)
    assert semantic_family_id((base,)) == semantic_family_id((renamed,))


def test_semantic_family_groups_renamings_and_separates_polarity() -> None:
    # A role swap only permutes which opaque symbol fills which role, so it is
    # alpha-equivalent and must stay in the same family, and therefore the same
    # split. Polarity is structural and must separate families.
    base = MeaningGraph((hand_literal("太郎", "花子", "本"),), (), (), None)
    swapped = MeaningGraph((hand_literal("花子", "太郎", "本"),), (), (), None)
    assert semantic_family_id((base,)) == semantic_family_id((swapped,))
    theme_swapped = MeaningGraph((hand_literal("太郎", "本", "花子"),), (), (), None)
    assert semantic_family_id((base,)) == semantic_family_id((theme_swapped,))
    negative = MeaningGraph(
        (Literal(hand_literal("太郎", "花子", "本").atom, Polarity.NEGATIVE),), (), (), None
    )
    assert semantic_family_id((base,)) != semantic_family_id((negative,))


def test_semantic_family_separates_a_different_role_structure() -> None:
    base = MeaningGraph((hand_literal("太郎", "花子", "本"),), (), (), None)
    reused = Literal(
        _atom(
            "送る",
            {"主体": constant("太郎"), "相手": constant("花子"), "対象": constant("本")},
        ),
        Polarity.POSITIVE,
    )
    other = MeaningGraph((reused,), (), (), None)
    assert semantic_family_id((base,)) != semantic_family_id((other,))


def test_a_family_beyond_the_exhaustive_bound_is_quarantined() -> None:
    names = ("太郎", "花子", "次郎", "本", "資料", "部品")
    assert len(names) > MAXIMUM_FAMILY_SYMBOLS
    literals = tuple(
        Literal(
            _atom("会う", {"主体": constant(names[index]), "相手": constant(names[index + 1])}),
            Polarity.POSITIVE,
        )
        for index in range(0, len(names) - 1, 2)
    )
    graph = MeaningGraph(literals, (), (), None)
    with pytest.raises(QuarantineError):
        semantic_family_id((graph,))


def test_input_normalization_is_an_audit_key_only() -> None:
    assert normalize_input("  太郎が  本を\r\n読んだ  ") == "太郎が 本を 読んだ"
    assert normalize_input("ｱ") == "ア"
    for row in rows():
        assert normalize_input(str(row["utterances"][0])) == str(row["utterances"][0])


def test_loader_rejects_malformed_custody() -> None:
    with pytest.raises(TypeError):
        load_rows(committed_corpus().decode("utf-8"))
    with pytest.raises(CorpusError):
        load_rows(committed_corpus().rstrip(b"\n"))
    first = json.loads(committed_corpus().split(b"\n")[0].decode("utf-8"))
    approved = dict(first)
    approved["review_status"] = "accepted"
    with pytest.raises(CorpusError):
        load_rows(json.dumps(approved).encode("utf-8") + b"\n")
    short = dict(first)
    del short["semantic_family_id"]
    with pytest.raises(CorpusError):
        load_rows(json.dumps(short).encode("utf-8") + b"\n")
    unknown_split = dict(first)
    unknown_split["split"] = "test"
    with pytest.raises(CorpusError):
        load_rows(json.dumps(unknown_split).encode("utf-8") + b"\n")


def test_a_non_injective_gold_assignment_is_rejected() -> None:
    from kotowake.v3.japanese.corpus import ExampleSpec, _chunk

    spec = ExampleSpec(
        "broken",
        "role_swap",
        "one_reading",
        "読んだ",
        (_chunk("太郎", "が", "主体"), _chunk("本", "を", "対象")),
        role_variants=(("主体", "主体"),),
    )
    with pytest.raises(CorpusError):
        build_rows((spec,))


def test_a_rendering_order_must_permute_the_chunks() -> None:
    from kotowake.v3.japanese.corpus import ExampleSpec, _chunk

    spec = ExampleSpec(
        "broken_order",
        "particle_permutation",
        "one_reading",
        "読んだ",
        (_chunk("太郎", "が", "主体"), _chunk("本", "を", "対象")),
        order=(0, 0),
    )
    with pytest.raises(CorpusError):
        build_rows((spec,))


def test_control_digests_exist_exactly_for_separation_phenomena() -> None:
    for row in rows():
        phenomenon = str(row["phenomenon"])
        needs_control = phenomenon in (
            "role_swap",
            "negation",
            "possession_path",
            "relative_clause",
        )
        assert (row["control_graph_sha256"] is not None) is needs_control
        if needs_control:
            assert row["control_graph_sha256"] not in [
                item["meaning_graph_sha256"] for item in row["accepted_gold_graphs"]
            ]
