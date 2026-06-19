"""基礎アトム: 述語 + 役割付き引数 + 様相。

役割名は日本語の深層格ラベルをそのまま使う（格助詞からの写像先。CLAUDE.md §2.2）。
「納期短縮が可能」と「納期短縮の義務」は別命題なので、様相はアトムの同一性に含める。

引数は正準順（役割名のソート順）に正規化される。これにより語順・記述順の違いが
同一アトムに潰れる — 日本語のスクランブリング不変性を JIR レベルで保証する仕組み。

M3 拡張: 引数の値に変数（Variable）を許容する。変数は ?X 形式で表記され、
規則（Rule）の条件・結論でのみ使用可能。事実（Fact）の引数は基礎項（定数のみ）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Union

# 様相演算子（アトム同一性の一部）
MODALITIES = ("可能", "義務", "禁止")

# 推奨役割語彙（AGENTS.md §6）。未知の役割も受理し、validator が警告する。
ROLES = (
    "主体",
    "対象",
    "相手",
    "場所",
    "時点",
    "原因",
    "目的",
    "手段",
    "起点",
    "方向",
    "左",
    "右",
    "値",
    "集合",
    "要素",
    "個数",
    "開始",
    "終了",
    "日数",
)

# 引数の値の型: 定数（str）または変数（Variable）
ArgValue = Union[str, "Variable"]


@dataclass(frozen=True)
class Variable:
    """Datalog 変数。規則内で全称量化される。

    JIR 表記では ?X, ?Y, ?人 のように ? を前置する。
    変数は英大文字または日本語で命名できる。
    """

    name: str

    def __str__(self) -> str:
        return f"?{self.name}"


@dataclass(frozen=True)
class Atom:
    predicate: str
    args: tuple[tuple[str, ArgValue], ...] = ()
    modality: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", tuple(sorted(self.args)))
        if self.modality is not None and self.modality not in MODALITIES:
            raise ValueError(f"未知の様相: {self.modality!r}（{MODALITIES} のいずれか）")

    @classmethod
    def make(
        cls,
        predicate: str,
        args: Mapping[str, ArgValue] | None = None,
        modality: str | None = None,
    ) -> "Atom":
        return cls(predicate, tuple(sorted((args or {}).items())), modality)

    def role(self, name: str) -> ArgValue | None:
        for r, v in self.args:
            if r == name:
                return v
        return None

    @property
    def variables(self) -> frozenset[Variable]:
        """このアトムに含まれる全変数。基礎アトム（事実）では空。"""
        return frozenset(v for _, v in self.args if isinstance(v, Variable))

    @property
    def is_ground(self) -> bool:
        """変数を含まない（= 事実として登録可能な）アトムか。"""
        return len(self.variables) == 0

    def substitute(self, bindings: Mapping[Variable, str]) -> "Atom":
        """変数を置換した新しいアトムを返す（基礎化）。"""
        new_args: list[tuple[str, str]] = []
        for role, val in self.args:
            if isinstance(val, Variable):
                if val in bindings:
                    new_args.append((role, bindings[val]))
                else:
                    # 未束縛変数はそのまま残す（部分置換を許容）
                    new_args.append((role, val))  # type: ignore[arg-type]
            else:
                new_args.append((role, val))
        return Atom(self.predicate, tuple(new_args), self.modality)

    def __str__(self) -> str:
        parts = [f"{r}={v}" for r, v in self.args]
        if self.modality is not None:
            parts.append(self.modality)
        return f"{self.predicate}({', '.join(parts)})"
