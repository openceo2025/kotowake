"""AST → ベクトル符号化。

日本語の助詞は「値に作用する演算子」である、という構想をそのまま実装に写す。

```text
渡す(主体=太郎, 対象=本, 相手=花子) = 真

  bundle(
    bind(<述語>, 渡す),
    bind(主体, 太郎),
    bind(対象, 本),
    bind(相手, 花子),
    bind(<真理値>, 真),
  )
```

役割が束縛の鍵、値が束縛される側である。束ねは可換なので、
**語順を入れ替えても同一のベクトルになる**（G2 完了条件1）。

逆に `unbind(V, 主体)` を cleanup memory に通して確定しなければ、
その役割は束縛されていない = 穴である（G2 完了条件2）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..jir.ast import AstAtom, AstDocument, AstLiteral
from .codebook import Codebook, Recall
from .hyper import DEFAULT_DIMENSION, Vector, bind, bundle, unbind

# 構造上の鍵。役割名と衝突しないよう山括弧で囲む。
KEY_PREDICATE = "<述語>"
KEY_TRUTH = "<真理値>"
KEY_MODALITY = "<様相>"
KEY_MODE = "<モード>"
KEY_KIND = "<種別>"
KEY_CONDITION = "<条件>"
KEY_CONCLUSION = "<結論>"

STRUCTURAL_KEYS = (
    KEY_PREDICATE,
    KEY_TRUTH,
    KEY_MODALITY,
    KEY_MODE,
    KEY_KIND,
    KEY_CONDITION,
    KEY_CONCLUSION,
)


@dataclass
class AstEncoder:
    """AST を役割-値束縛のベクトルへ写す。

    符号化に現れたシンボルは自動的に codebook へ登録される。
    したがって逆束縛の照会先は「この文書が知っている語」になる。
    """

    dimension: int = DEFAULT_DIMENSION
    codebook: Codebook | None = None
    compositional: bool = False

    def __post_init__(self) -> None:
        if self.codebook is None:
            self.codebook = Codebook(
                STRUCTURAL_KEYS,
                dimension=self.dimension,
                compositional=self.compositional,
            )
        else:
            self.codebook.extend(STRUCTURAL_KEYS)
            self.dimension = self.codebook.dimension
            self.compositional = self.codebook.compositional

    def _sym(self, name: str) -> Vector:
        assert self.codebook is not None
        return self.codebook.vector(name)

    def encode_atom(self, atom: AstAtom) -> Vector:
        """アトムを束ねる。役割が鍵、値が中身。"""
        parts = [bind(self._sym(KEY_PREDICATE), self._sym(atom.predicate))]
        for role, value in atom.roles:
            parts.append(bind(self._sym(role), self._sym(value)))
        if atom.modality:
            parts.append(bind(self._sym(KEY_MODALITY), self._sym(atom.modality)))
        return bundle(parts)

    def encode_literal(self, literal: AstLiteral) -> Vector:
        """リテラル = アトム + 真理値 + モード。"""
        parts = [
            self.encode_atom(literal.atom),
            bind(self._sym(KEY_TRUTH), self._sym(str(literal.value))),
        ]
        if literal.mode and literal.mode != "asserted":
            parts.append(bind(self._sym(KEY_MODE), self._sym(literal.mode)))
        return bundle(parts)

    def encode_document(self, document: AstDocument) -> Vector:
        """文書全体を束ねる。文の順序は結果に影響しない。"""
        parts: list[Vector] = []

        for fact in document.facts:
            parts.append(
                bind(self._sym("事実"), self.encode_literal(fact.literal))
            )
        for rule in document.rules:
            conditions = bundle(
                [self.encode_literal(c) for c in rule.conditions]
            ) if rule.conditions else None
            rule_parts = [bind(self._sym(KEY_CONCLUSION), self.encode_literal(rule.conclusion))]
            if conditions is not None:
                rule_parts.append(bind(self._sym(KEY_CONDITION), conditions))
            parts.append(bind(self._sym(rule.kind), bundle(rule_parts)))
        for query in document.queries:
            parts.append(bind(self._sym("質問"), self.encode_atom(query.atom)))
        for focus in document.focuses:
            parts.append(bind(self._sym("限定"), self.encode_literal(focus.literal)))

        if not parts:
            from .hyper import zero

            return zero(self.dimension)
        return bundle(parts)

    def encode_jir(self, jir_text: str) -> Vector:
        return self.encode_document(AstDocument.from_jir_text(jir_text))

    # ------------------------------------------------------------------
    # 逆束縛（穴の同定）
    # ------------------------------------------------------------------

    def probe_role(
        self,
        composite: Vector,
        role: str,
        *,
        candidates: Iterable[str] | None = None,
    ) -> Recall:
        """合成ベクトルから役割の値を逆束縛して引き当てる。

        確定できなければ `Recall.is_hole` が真になる。探索ではなく
        逆演算の失敗として穴が出る、というのが本メソッドの主張である。
        """
        assert self.codebook is not None
        return self.codebook.recall(
            unbind(composite, self._sym(role)), candidates=candidates
        )

    def probe_predicate(
        self, composite: Vector, *, candidates: Iterable[str] | None = None
    ) -> Recall:
        return self.probe_role(composite, KEY_PREDICATE, candidates=candidates)

    def probe_truth(
        self, composite: Vector, *, candidates: Iterable[str] | None = None
    ) -> Recall:
        return self.probe_role(composite, KEY_TRUTH, candidates=candidates)


def encode_jir(jir_text: str, *, dimension: int = DEFAULT_DIMENSION) -> Vector:
    """使い捨ての符号化。codebook を共有しないので比較には使わないこと。"""
    return AstEncoder(dimension=dimension).encode_jir(jir_text)
