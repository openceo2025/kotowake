"""証明列（Trace）の記録構造。

すべての事実登録・規則発火・衝突解決を記録する。Trace を捨てる変更は禁止
（AGENTS.md §15）。レンダラはこの describe() を日本語の「根拠:」に変換する。
"""

from __future__ import annotations

from dataclasses import dataclass

from .atoms import Atom
from .truth_values import TruthValue


@dataclass(frozen=True)
class TraceStep:
    def describe(self) -> str:  # pragma: no cover - 抽象基底
        raise NotImplementedError

    @property
    def atom(self) -> Atom:  # pragma: no cover - 抽象基底
        raise NotImplementedError


@dataclass(frozen=True)
class FactAssertion(TraceStep):
    fact_id: str
    _atom: Atom
    value: TruthValue

    @property
    def atom(self) -> Atom:
        return self._atom

    def describe(self) -> str:
        return f"事実 {self.fact_id}: {self._atom} = {self.value}"


@dataclass(frozen=True)
class RuleFiring(TraceStep):
    rule_id: str
    kind: str  # 規則 | 例外
    _atom: Atom
    value: TruthValue
    used: tuple[tuple[Atom, TruthValue], ...]
    weakened: bool = False  # 推定条件により結論が弱められたか

    @property
    def atom(self) -> Atom:
        return self._atom

    @property
    def used_atoms(self) -> tuple[Atom, ...]:
        return tuple(a for a, _ in self.used)

    def describe(self) -> str:
        conds = " かつ ".join(f"{a} = {v}" for a, v in self.used)
        note = "（推定条件のため結論を推定に弱化）" if self.weakened else ""
        return f"{self.kind} {self.rule_id} 発火: {conds} により {self._atom} = {self.value}{note}"


@dataclass(frozen=True)
class SolverEvaluation(TraceStep):
    solver: str
    _atom: Atom
    value: TruthValue
    inputs: tuple[tuple[str, str], ...]
    reason: str = ""

    @property
    def atom(self) -> Atom:
        return self._atom

    def describe(self) -> str:
        reason = f"（{self.reason}）" if self.reason else ""
        return f"制約評価 {self.solver}: {self._atom} = {self.value}{reason}"


@dataclass(frozen=True)
class InquiryOrdering(TraceStep):
    """不足前提を情報利得順に並べた記録（roadmap-v3 G5）。

    「なぜこの問いを先に選んだか」を証明列に残すためのステップ。
    既定の推論経路では生成されない。順序づけを明示的に要求したときだけ
    追加される加算的な記録であり、結論・真理値には一切影響しない。
    """

    _atom: Atom  # 目標アトム
    dimension: int  # 順序づけ前の未知次元 = 不足前提の個数
    ordered: tuple[tuple[str, str], ...] = ()  # (前提アトム, 選んだ理由)

    @property
    def atom(self) -> Atom:
        return self._atom

    def describe(self) -> str:
        head = f"問いの順序づけ: {self._atom} の未知前提 {self.dimension} 件を情報利得順に整列"
        lines = [head]
        for index, (premise, reason) in enumerate(self.ordered, start=1):
            lines.append(f"  {index}. {premise} — {reason}")
        return "\n".join(lines)


@dataclass(frozen=True)
class ConflictResolution(TraceStep):
    _atom: Atom
    winners: tuple[str, ...]  # 勝ち残った主張の出所ID
    losers: tuple[str, ...]  # 退けられた主張の出所ID
    reason: str  # 明示的優先 / 事実の優先 / 例外規則の優先 / 確定の優先 / 併合
    value: TruthValue
    competing: tuple[tuple[str, str, TruthValue], ...] = ()
    tension: int = 0  # 確定が吸収した反対証拠の量（CLAUDE.md §4「証明列に緊張を記録」）

    @property
    def atom(self) -> Atom:
        return self._atom

    def describe(self) -> str:
        """日本語の「根拠:」行。

        `tension` は意図的にここへ出さない。レンダラ出力は golden・凍結評価が
        文字列一致で固定しているため、G0（表現の変更のみ）では変えない。
        緊張は構造データとして TraceRecord.tension に永続化する。
        """
        if self.losers:
            return (
                f"衝突解決: {self._atom} について {'/'.join(self.winners)} が "
                f"{'/'.join(self.losers)} に優先（{self.reason}） → {self.value}"
            )
        if self.competing:
            claims = " / ".join(
                f"{source_id}({source_kind})={value}"
                for source_id, source_kind, value in self.competing
            )
            return (
                f"衝突: {self._atom} は解決不能（{self.reason}） → {self.value}。"
                f"競合: {claims}"
            )
        return f"衝突: {self._atom} は解決不能（{self.reason}） → {self.value}"
