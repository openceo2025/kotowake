"""Fixed injected-meaning dialogues, not a natural-language interpreter."""
from dataclasses import fields, is_dataclass, replace
from enum import Enum
from fractions import Fraction
import json
import math

from ..core import (
    SortId, SymbolId, PredicateId, VarId, SourceId, ConstantRef, VariableRef,
    TypedEquality, Literal, Polarity, Atom, PredicateSignature, RoleSpec, RoleId,
    Binding, TruthQuery,
)
from .program import SortDomain, FunctionSignature, AttributeSlot, SourceBundle, SlotQuery, MeaningProgram, add_source, SourceConflict
from .pipeline import ProgramCandidate, ProgramBatch, evaluate_program_batch, select_candidate


def injected_world(second_name="アキ"):
    """One explicit world, two externally supplied possible query referents."""
    entity, name = SortId("individual"), SortId("name")
    people = tuple(SymbolId(s) for s in ("私", "犬1", "犬2"))
    domains = (SortDomain(entity, people), SortDomain(name, (SymbolId("アキ"), SymbolId("ハル"))))
    function = FunctionSignature(PredicateId("name_of"), entity, name)
    slots = tuple(AttributeSlot(VarId("name." + p.value), function, ConstantRef(p, entity)) for p in people)
    refs = tuple(VariableRef(s.id, name) for s in slots)
    signature = PredicateSignature(PredicateId("owns"), (RoleSpec(RoleId("owner"), entity), RoleSpec(RoleId("owned"), entity)))
    owns = tuple(Literal(Atom(signature, (Binding(RoleId("owner"), ConstantRef(people[0], entity)),
                                       Binding(RoleId("owned"), ConstantRef(p, entity)))), Polarity.POSITIVE) for p in people[1:])
    sources = (
        SourceBundle(SourceId("turn.1"), (TypedEquality(refs[0], ConstantRef(SymbolId("ハル"), name)),)),
        SourceBundle(SourceId("turn.2"), (TypedEquality(refs[0], refs[1]), owns[0])),
        SourceBundle(SourceId("turn.3"), (TypedEquality(refs[2], ConstantRef(SymbolId(second_name), name)), owns[1])),
    )
    return tuple(MeaningProgram(domains, slots, sources, SlotQuery(s.id)) for s in slots[1:])


def _batch(programs, *, complete=True, weights=None):
    weights = weights or (Fraction(1, len(programs)),) * len(programs)
    return ProgramBatch("犬の名前", tuple(ProgramCandidate(f"interpretation.{i}", p, w) for i, (p, w) in enumerate(zip(programs, weights))), complete)


def _json(value):
    if isinstance(value, Fraction):
        return {"numerator": value.numerator, "denominator": value.denominator}
    if isinstance(value, Enum):
        return value.name
    if is_dataclass(value):
        return {f.name: _json(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, tuple):
        return [_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def demo_report():
    first, second = injected_world()
    disagree = _batch((first, second))
    selected = select_candidate(disagree, "interpretation.1")
    atom = next(s.atom for b in first.sources for s in b.statements if isinstance(s, Literal))
    unknown = replace(first, sources=(), query=TruthQuery(atom))
    contradiction = add_source(replace(first, query=TruthQuery(atom)), SourceBundle(SourceId("denial"), (Literal(atom, Polarity.NEGATIVE),)))
    replay = add_source(first, first.sources[0])
    renamed = replace(first, domains=tuple(reversed(first.domains)), slots=tuple(reversed(first.slots)))
    conflicting = add_source(first, SourceBundle(SourceId("conflicting-name"), (
        TypedEquality(VariableRef(first.query.slot_id, SortId("name")), ConstantRef(SymbolId("アキ"), SortId("name"))),)))
    scenarios = (
        ("C1", "私と同名の犬1の名前は？", _batch((first,)), {}),
        ("C2", "二匹とも同名。どちらの犬か未確定でも名前は？", _batch(injected_world("ハル")), {}),
        ("C3", "犬1か犬2か未確定。名前は？", disagree, {}),
        ("C4", "解釈全体を犬2の読みへ明示確定した。名前は？", selected, {}),
        ("C5-N", "所有の観測がまだない。所有している？", _batch((unknown,)), {}),
        ("C5-B", "所有の肯定と否認が記録されている。所有している？", _batch((contradiction,)), {}),
        ("C6", "同じ出典を再送した。犬1の名前は？", _batch((replay,)), {}),
        ("C7", "宣言の順序だけを変えた。犬1の名前は？", _batch((renamed,)), {}),
        ("C8-missing", "解釈を探し切れていない。", _batch((first,), complete=False, weights=(Fraction(1, 2),)), {}),
        ("C8-compile", "コンパイル予算が不足している。", _batch((first,)), {"max_compile_cells": 1}),
        ("C8-inference", "推論予算が不足している。", _batch((first,)), {"max_assignments": 1}),
        ("C8-inconsistent", "単値の名前への制約が両立しない。", _batch((conflicting,)), {}),
    )
    cases = []
    for cid, text, batch, limits in scenarios:
        budgets = dict(max_compile_cells=1024, max_assignments=1024, max_total_assignments=4096)
        budgets.update(limits)
        cases.append({"id": cid, "utterance_description": text, "input": _json(batch),
                      "result": _json(evaluate_program_batch(batch, **budgets))})
    rejected = []
    for label, operation in (
        ("source_conflict", lambda: add_source(first, SourceBundle(first.sources[0].source_id, ()))),
        ("unknown_query_slot", lambda: replace(first, query=SlotQuery(VarId("absent")))),
    ):
        try:
            operation()
        except (SourceConflict, ValueError) as exc:
            rejected.append({"case": label, "status": "REJECTED", "reason": str(exc)})
        else:
            raise AssertionError("invalid demonstration input was accepted")
    return {"schema": "r1-semantic-demo.1", "input_mode": "injected_meaning_not_natural_language",
            "notice": "注入した意味入力による接続デモ。日本語自由入力の解析・学習・一般的な所有検索は行わない。",
            "selection": {"before": _json(disagree), "after": _json(selected), "scope": "whole_interpretation"},
            "cases": cases, "rejections": rejected}


def main():
    print(json.dumps(demo_report(), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
