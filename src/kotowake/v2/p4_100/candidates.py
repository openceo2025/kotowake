"""候補集合の生成。**A と B で同一でなければならない。**

## なぜ生成を共有するのか

A/B で候補集合が違えば、出た差はモデルの差ではなく候補の差である。
生成は決定的な一つの関数に閉じ込め、モデルには**点を付けることしか
させない**。

## 自由生成をしない

候補は規則層の出力を出発点にした**書き換え**として作る。
NN に JIR 文字列を書かせない（CLAUDE.md §2.1、AGENTS.md §19.6）。
書き換えてよいのは述語名だけで、役割・真理値・条件構造には触れない。
否定・条件・真理値を NN に決めさせないという方針の実装である。

## gold を見ない

語彙は train の gold から作る（`models.candidate_pool.build_lexicon` が
評価用コーパスを拒否する）。評価対象自身の gold は候補生成に使わない。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from ...models.candidate_pool import candidate_pool, predicates_in
from ...models.repair import RepairProposal, apply_repairs


@dataclass(frozen=True)
class Candidate:
    """一つの JIR 候補。"""

    jir: str
    origin: str          # "rule" か "rewrite"
    replaced: tuple[tuple[str, str], ...] = ()   # (元の述語, 置換後)


@dataclass(frozen=True)
class CandidateSet:
    """一つの入力に対する候補の集合。

    先頭は必ず規則層の出力である。同点のとき規則層が残るという約束を、
    順序で担保する（`v2.ranker` の並び替えは安定である）。
    """

    example_id: str
    sentence: str
    rule_jir: str
    candidates: tuple[Candidate, ...]
    pool: tuple[str, ...] = field(default=())

    @property
    def jirs(self) -> tuple[str, ...]:
        return tuple(c.jir for c in self.candidates)


def generate_candidates(
    example_id: str,
    sentence: str,
    rule_jir: str,
    lexicon: Sequence[str],
    *,
    max_candidates: int = 32,
) -> CandidateSet:
    """規則層の出力から、述語を差し替えた候補を決定的に作る。

    述語が複数あるとき、全組み合わせを作ると指数的に増える。
    **一度に一つの述語だけを差し替える**（ハミング距離 1）。
    複数箇所が同時に誤っている例は取り逃すが、候補数が予測可能になり、
    A/B の計算予算を揃えられる。

    `max_candidates` は打ち切りではなく上限の宣言である。超える場合は
    語彙側の順序（`build_lexicon` がソート済み）で先頭から取る。
    決定的でなければ A/B が再現しない。
    """
    rule_predicates = predicates_in(rule_jir)
    pool = candidate_pool(rule_jir, sentence, lexicon, include_morphology=False)

    candidates = [Candidate(jir=rule_jir, origin="rule")]
    if not rule_jir.strip() or not rule_predicates:
        return CandidateSet(example_id, sentence, rule_jir, tuple(candidates), tuple(pool))

    seen = {rule_jir}
    budget = max_candidates - 1
    for original in rule_predicates:
        for replacement in pool:
            if budget <= 0:
                break
            if replacement == original:
                continue
            patched = apply_repairs(
                rule_jir, [RepairProposal(original, replacement, 1.0)]
            )
            if patched in seen:
                continue
            seen.add(patched)
            candidates.append(
                Candidate(
                    jir=patched,
                    origin="rewrite",
                    replaced=((original, replacement),),
                )
            )
            budget -= 1
        if budget <= 0:
            break

    return CandidateSet(
        example_id, sentence, rule_jir, tuple(candidates), tuple(pool)
    )
