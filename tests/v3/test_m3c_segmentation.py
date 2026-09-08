"""Closed-class segmentation and registry tests for M3-C."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from kotowake.v3 import japanese
from kotowake.v3.japanese import (
    JapaneseEnumerationError,
    SegmentationError,
    StructureError,
    TokenKind,
    registry_document,
    registry_sha256,
    segment,
)
from kotowake.v3.japanese.registry import (
    CONSTANT_NAMES,
    PARTICLE_ROLES,
    PARTICLE_ROLE_WEIGHT,
    PREDICATE_FORMS,
    PREDICATE_ROLES,
    permitted_roles,
    required_roles,
)
from kotowake.v3.japanese.segmentation import LEXICON, predicate_of


def kinds(utterance: str) -> list[tuple[str, str]]:
    return [(token.surface, token.kind.value) for token in segment(utterance)]


def test_error_hierarchy_is_typed() -> None:
    assert JapaneseEnumerationError.__bases__ == (ValueError,)
    assert SegmentationError.__bases__ == (JapaneseEnumerationError,)
    assert StructureError.__bases__ == (JapaneseEnumerationError,)


def test_segmentation_splits_a_full_clause_into_pinned_tokens() -> None:
    assert kinds("太郎が花子に本を渡した") == [
        ("太郎", "noun"),
        ("が", "particle"),
        ("花子", "noun"),
        ("に", "particle"),
        ("本", "noun"),
        ("を", "particle"),
        ("渡した", "predicate"),
    ]


def test_segmentation_spans_are_half_open_code_point_intervals() -> None:
    utterance = "太郎が本を読んだ"
    tokens = segment(utterance)
    assert [(token.start, token.end) for token in tokens] == [(0, 2), (2, 3), (3, 4), (4, 5), (5, 8)]
    for token in tokens:
        assert utterance[token.start : token.end] == token.surface
    assert tokens[-1].end == len(utterance)


def test_segmentation_prefers_the_longest_lexicon_entry() -> None:
    assert kinds("太郎が本を読まなかった")[-1] == ("読まなかった", "predicate")
    assert kinds("太郎が本を読まない")[-1] == ("読まない", "predicate")
    assert kinds("太郎が会社に本を置いた")[2] == ("会社", "noun")
    assert kinds("太郎が点検しない")[-1] == ("点検しない", "predicate")


def test_segmentation_fails_closed_outside_the_pinned_lexicon() -> None:
    with pytest.raises(SegmentationError):
        segment("太郎が犬を見た")
    with pytest.raises(SegmentationError):
        segment("   ")
    with pytest.raises(TypeError):
        segment(None)


def test_every_predicate_form_maps_to_a_registered_predicate() -> None:
    for surface, (predicate, polarity) in PREDICATE_FORMS.items():
        assert predicate in PREDICATE_ROLES
        assert polarity.value in ("positive", "negative")
        assert LEXICON[surface] is TokenKind.PREDICATE
    for predicate in ("渡す", "送る", "置く", "行く", "会う", "読む", "買う", "点検する", "必要"):
        forms = [surface for surface, (name, _) in PREDICATE_FORMS.items() if name == predicate]
        assert len(forms) == 4


def test_predicate_of_rejects_a_non_predicate_token() -> None:
    token = segment("太郎が本を読んだ")[0]
    with pytest.raises(StructureError):
        predicate_of(token)


def test_particle_roles_are_permitted_by_at_least_one_signature() -> None:
    declared = {role for roles in PREDICATE_ROLES.values() for role, _ in roles}
    for particle, roles in PARTICLE_ROLES.items():
        assert roles
        for role in roles:
            assert role in declared
            assert (particle, role) in PARTICLE_ROLE_WEIGHT


def test_send_licenses_the_two_way_ni_reading() -> None:
    assert set(permitted_roles("送る")) >= {"相手", "場所"}
    assert "相手" not in required_roles("送る")
    assert "場所" not in required_roles("送る")


def test_every_constant_is_segmentable_as_one_noun() -> None:
    for name in CONSTANT_NAMES:
        tokens = segment(name)
        assert len(tokens) == 1
        assert tokens[0].kind is TokenKind.NOUN


def test_registry_digest_is_stable_and_lowercase() -> None:
    digest = registry_sha256()
    assert len(digest) == 64
    assert set(digest) <= set("0123456789abcdef")
    assert digest == registry_sha256()
    document = registry_document()
    assert set(document) == {"sorts", "predicates", "constants", "particle_roles"}
    assert document["sorts"] == ["実体"]


def test_source_files_respect_the_declared_import_boundary() -> None:
    allowed = {
        "__future__",
        "dataclasses",
        "enum",
        "hashlib",
        "itertools",
        "json",
        "math",
        "typing",
        "unicodedata",
        "kotowake.v3.core.types",
        "kotowake.v3.semantics",
        "kotowake.v3.semantics.serialization",
        "kotowake.v3.japanese.registry",
        "kotowake.v3.japanese.segmentation",
        "kotowake.v3.japanese.enumeration",
        "kotowake.v3.japanese.corpus",
        "kotowake.v3.japanese.evaluation",
    }
    package = Path(japanese.__file__).parent
    for path in sorted(package.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name in allowed, (path.name, alias.name)
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, path.name
                assert node.module in allowed, (path.name, node.module)
