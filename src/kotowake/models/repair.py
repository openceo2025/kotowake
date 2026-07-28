"""規則層の出力を候補として並べ、NN の修復案を添える（N4）。

docs/nn-input-layer-design.md §6 N4。
**規則層と同点なら規則層を優先する。** NN は候補を足すだけであり、
規則層を置き換えない。CLAUDE.md §2.1 の「NN は入出力インターフェース
であって推論者ではない」に沿う。

## なぜ確信度で足切りするのか

選択器を無条件に当てると、規則層が偶然当てていた述語まで書き換えて
壊す。実測で 19 件直して 4 件壊していた
（docs/reports/v2-predicate-selector.md §2）。

そこで修復案には選択器の確率を `model_score` として持たせ、
規則層の候補には閾値を持たせる。確率が閾値を下回れば規則層が勝つ。
閾値は dev で決める。gold は使わない — 推論時に gold は無い。

## 依存の隔離

torch を要するのはこの階層だけである。`v2/ranker.py` は
候補を受け取るだけで、NN の存在を知らない。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

ATOM = re.compile(r"([^\s(,=?]+)\(")

# 規則層の候補に与える既定の確信度。修復案の確率がこれを超えなければ
# 規則層が勝つ。dev で調整する値であり、理論的な意味は無い。
DEFAULT_RULE_CONFIDENCE = 0.9


@dataclass(frozen=True)
class RepairProposal:
    """述語一つの書き換え案。"""

    original: str
    replacement: str
    confidence: float

    @property
    def changes_anything(self) -> bool:
        return self.original != self.replacement


def predicates_in(jir: str) -> list[str]:
    """JIR に現れる述語を、重複を除いて出現順に返す。"""
    found = [p for p in ATOM.findall(jir) if not p.startswith("?")]
    return list(dict.fromkeys(found))


def apply_repairs(jir: str, repairs: Sequence[RepairProposal]) -> str:
    """述語だけを書き換える。役割も真理値も構造も触らない。"""
    patched = jir
    for repair in repairs:
        if not repair.changes_anything:
            continue
        patched = re.sub(
            rf"(?<![^\s(,=?]){re.escape(repair.original)}\(",
            f"{repair.replacement}(",
            patched,
        )
    return patched


def build_candidates(
    rule_jir: str,
    repairs: Sequence[RepairProposal],
    *,
    rule_confidence: float = DEFAULT_RULE_CONFIDENCE,
) -> list[tuple[str, str, float]]:
    """(candidate_id, jir, model_score) を返す。

    先頭は必ず規則層の出力である。ranker が同点で並べたときに
    規則層が残るよう、確信度でも順序でも規則層を先に置く。
    """
    candidates = [("rule", rule_jir, rule_confidence)]

    applied = [r for r in repairs if r.changes_anything]
    if not applied:
        return candidates

    # 修復案全体の確信度は、書き換えた述語の最小値にする。
    # 一つでも自信の無い書き換えが混ざれば、その案全体を信用しない。
    # CLAUDE.md §2.4 の「結論の強度 = 全条件の強度の最小」と同じ考え方。
    confidence = min(r.confidence for r in applied)
    patched = apply_repairs(rule_jir, applied)
    if patched != rule_jir:
        candidates.append(("rule+repair", patched, confidence))

    return candidates
