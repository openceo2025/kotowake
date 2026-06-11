"""基礎アトム: 述語 + 役割付き引数 + 様相。

役割名は日本語の深層格ラベルをそのまま使う（格助詞からの写像先。CLAUDE.md §2.2）。
「納期短縮が可能」と「納期短縮の義務」は別命題なので、様相はアトムの同一性に含める。

引数は正準順（役割名のソート順）に正規化される。これにより語順・記述順の違いが
同一アトムに潰れる — 日本語のスクランブリング不変性を JIR レベルで保証する仕組み。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

# 様相演算子（アトム同一性の一部）
MODALITIES = ("可能", "義務", "禁止")

# 推奨役割語彙（AGENTS.md §6）。未知の役割も受理し、validator が警告する。
ROLES = ("主体", "対象", "相手", "場所", "時点", "原因", "目的", "手段", "起点", "方向")


@dataclass(frozen=True)
class Atom:
    predicate: str
    args: tuple[tuple[str, str], ...] = ()
    modality: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", tuple(sorted(self.args)))
        if self.modality is not None and self.modality not in MODALITIES:
            raise ValueError(f"未知の様相: {self.modality!r}（{MODALITIES} のいずれか）")

    @classmethod
    def make(
        cls,
        predicate: str,
        args: Mapping[str, str] | None = None,
        modality: str | None = None,
    ) -> "Atom":
        return cls(predicate, tuple(sorted((args or {}).items())), modality)

    def role(self, name: str) -> str | None:
        for r, v in self.args:
            if r == name:
                return v
        return None

    def __str__(self) -> str:
        parts = [f"{r}={v}" for r, v in self.args]
        if self.modality is not None:
            parts.append(self.modality)
        return f"{self.predicate}({', '.join(parts)})"
