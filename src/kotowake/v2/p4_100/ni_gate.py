"""「に」役割候補を比較経路へ通すための保守ゲート。

候補生成と採点を分けるため、ここでは役割候補以外の編集を受け付けない。
真理値・否定・条件・命題種別の変更は候補生成の責務外であり、入力由来の
役割候補を増やす実験に混ぜてはいけない。
"""

from __future__ import annotations

from collections.abc import Iterable

from ..typed_candidates import TypedCandidate


class NiSelectionGate:
    """P4-105C の「に」役割候補を決定的に選別する。"""

    name = "ni-role-inventory-v1"
    _ALLOWED = frozenset({"rule", "role_relabel", "role_inject"})

    @classmethod
    def _operations(cls, candidate: TypedCandidate) -> tuple[str, ...]:
        return tuple(part for part in candidate.operation.split("+") if part)

    @classmethod
    def admit(cls, candidate: TypedCandidate, baseline_jir: str) -> bool:
        ops = cls._operations(candidate)
        if not ops or not set(ops).issubset(cls._ALLOWED):
            return False
        # 構造と論理演算子はこのゲートで変えてはならない。
        protected = ("もし", "ならば", "ただし", "優先", "否定", "可能", "義務", "禁止")
        return all(candidate.jir.count(token) == baseline_jir.count(token) for token in protected)

    def filter(
        self,
        candidates: Iterable[TypedCandidate],
        baseline_jir: str,
        *,
        max_candidates: int,
    ) -> tuple[TypedCandidate, ...]:
        out: list[TypedCandidate] = []
        seen: set[str] = set()
        for candidate in candidates:
            if candidate.jir in seen or not self.admit(candidate, baseline_jir):
                continue
            seen.add(candidate.jir)
            out.append(candidate)
            if len(out) >= max_candidates:
                break
        return tuple(out)
