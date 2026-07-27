"""全ターン自然言語の対話ループ（roadmap-v3 G6）。

CLAUDE.md §6.1 の正準シナリオを、すべて自然日本語で回す層。

```text
ユーザーの自然文
  → JIR へ変換して論理状態へ追加（ターン横断で保持）
  → 推論
      結論が出た       → Trace 接地の回答を返す
      未確定 かつ 未知  → 情報利得が最大の問いを1つ返す（G5）
  → ユーザーの短い返答（「あるよ」「まだです」）
  → 問いのアトムを継承して真理値だけ読み取り、事実として追加
  → 未解決の質問を自動再評価
  → 結論
```

## 境界

```text
論理層     : 真理割当・推論・矛盾・不足前提。学習しない。
問いの順序 : logic.inquiry（情報利得。ベクトル層は同点時のみ）
返答の解析 : nlp.response_turn（真理値のみ。述語と役割は問いから継承）
出力       : Trace に含まれる内容だけ。含まれない理由を足したら失敗。
```

読み取れない返答では事実を足さない。分からないものは分からないままにする。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..jir.renderer import render_query_result
from ..logic.atoms import Atom
from ..logic.engine import Fact
from ..logic.inquiry import AffinityFn, InquiryPlan, plan_inquiry
from ..logic.trace import InquiryOrdering, TraceStep
from ..logic.trace_schema import TraceRecord, trace_to_records
from ..logic.truth_values import TruthValue
from ..nlp.converter import NlpConversionError, natural_to_jir_result
from ..nlp.response_turn import ResponseReading, parse_response
from ..nlp.tokenizer import TokenizeError
from .questions import render_hole_questions
from .state import DialogueState

# ターンの種別
TURN_ACKNOWLEDGED = "受理"
TURN_ANSWER = "回答"
TURN_QUESTION = "質問"
TURN_CLARIFY = "確認"
TURN_ERROR = "エラー"


@dataclass(frozen=True)
class Turn:
    """1ターンの結果。すべての判断根拠を保持する。"""

    kind: str
    text: str
    input: str = ""
    jir: str = ""
    asked_atom: str = ""  # このターンが **問うている** アトム
    answered_atom: str = ""  # このターンで **答えを受け取った** アトム
    reading: ResponseReading | None = None
    trace: tuple[TraceRecord, ...] = ()
    plan: InquiryPlan | None = None
    grounded: bool = True
    grounding_errors: tuple[str, ...] = ()
    error: str = ""

    @property
    def resolved(self) -> bool:
        return self.kind == TURN_ANSWER

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "text": self.text,
            "input": self.input,
            "jir": self.jir,
            "asked_atom": self.asked_atom,
            "answered_atom": self.answered_atom,
            "reading": (
                {
                    "value": str(self.reading.value),
                    "matched": self.reading.matched,
                    "reason": self.reading.reason,
                }
                if self.reading
                else None
            ),
            "trace": [record.to_jsonable() for record in self.trace],
            "plan": self.plan.to_jsonable() if self.plan else None,
            "grounded": self.grounded,
            "grounding_errors": list(self.grounding_errors),
            "error": self.error,
        }


@dataclass
class Conversation:
    """自然言語ターンを跨いで論理状態を保つ対話。

    `affinity` を渡すと、問いの順序づけが同点になったときだけ
    ベクトル層のタイブレークが効く（既定では使わない）。
    """

    state: DialogueState = field(default_factory=DialogueState)
    affinity: AffinityFn | None = None
    asked: Atom | None = None  # 直前に投げた問いのアトム
    asked_history: list[str] = field(default_factory=list)
    _fact_counter: int = 0
    _unread_replies: int = 0  # 連続で読み取れなかった返答の数

    # ------------------------------------------------------------------
    # 入口
    # ------------------------------------------------------------------

    def seed_jir(self, jir_text: str) -> Turn:
        """JIR を直接与えて状態を作る。

        入力層（G3）の精度を切り離して対話ループ自体を測るための口。
        本番の対話経路ではなく、評価と再現のために使う。
        """
        from ..jir.parser import parse_document
        from ..jir.validator import assert_valid

        try:
            document = parse_document(jir_text)
            assert_valid(document, self.state.known_ids, self.state.known_rule_ids)
            self.state.add_document(document)
        except Exception as e:
            return Turn(kind=TURN_ERROR, text=f"入力エラー:\n{e}", jir=jir_text, error=str(e))

        follow = self._advance()
        if follow is None:
            return Turn(kind=TURN_ACKNOWLEDGED, text="受理した。", jir=jir_text)
        return Turn(
            kind=follow.kind,
            text=follow.text,
            jir=jir_text,
            asked_atom=follow.asked_atom,
            trace=follow.trace,
            plan=follow.plan,
            grounded=follow.grounded,
            grounding_errors=follow.grounding_errors,
        )

    def send(self, text: str) -> Turn:
        """1ターン分の自然文を処理する。"""
        unread_reply = False
        previously_asked = self.asked
        if self.asked is not None:
            reply = self._read_reply(text)
            if reply is not None:
                return reply
            # 返答として読めなければ、新しい主張として扱う（問いは保持したまま）
            unread_reply = True

        turn = self._read_statement(text)

        if (
            unread_reply
            and turn.kind == TURN_QUESTION
            and previously_asked is not None
            and turn.asked_atom == str(previously_asked)
        ):
            # 同じ問いを黙って繰り返さない。読めなかったことを明示する。
            # 明示しないと、理解できない返答が続いたときに同一の質問を
            # 無限に出し続けることになる。
            note = (
                f"返答として読み取れなかった: {text.strip()!r}\n"
                f"「はい」「いいえ」「わからない」のいずれかで答えてほしい。"
            )
            self._unread_replies += 1
            return Turn(
                kind=TURN_CLARIFY,
                text=f"{note}\n\n{turn.text}",
                input=text,
                jir=turn.jir,
                asked_atom=turn.asked_atom,
                trace=turn.trace,
                plan=turn.plan,
                grounded=turn.grounded,
                grounding_errors=turn.grounding_errors,
            )

        self._unread_replies = 0
        return turn

    # ------------------------------------------------------------------
    # 返答ターン
    # ------------------------------------------------------------------

    def _read_reply(self, text: str) -> Turn | None:
        """直前の問いに対する返答として読む。読めなければ None。"""
        assert self.asked is not None
        reading = parse_response(text)
        if reading is None:
            return None

        asked = self.asked
        if not reading.assertable:
            # 不明は事実ではない。足さずに、次に効く問いへ進む。
            self.asked = None
            follow = self._advance()
            note = (
                f"{asked} は不明のままとして扱う（{reading.reason}）。\n"
                "推測で埋めることはしない。"
            )
            return Turn(
                kind=follow.kind if follow else TURN_CLARIFY,
                text=f"{note}\n\n{follow.text}" if follow else note,
                input=text,
                asked_atom=follow.asked_atom if follow else "",
                answered_atom=str(asked),
                reading=reading,
                trace=follow.trace if follow else (),
                plan=follow.plan if follow else None,
                grounded=follow.grounded if follow else True,
                grounding_errors=follow.grounding_errors if follow else (),
            )

        self._fact_counter += 1
        fact_id = f"F返答{self._fact_counter}"
        self.state.facts.append(Fact(fact_id, asked, reading.value))
        self.asked = None

        follow = self._advance()
        head = f"{asked} = {reading.value} として受け取った（{reading.reason}）。"
        if follow is None:
            return Turn(
                kind=TURN_ACKNOWLEDGED,
                text=head,
                input=text,
                answered_atom=str(asked),
                reading=reading,
            )
        return Turn(
            kind=follow.kind,
            text=f"{head}\n\n{follow.text}",
            input=text,
            asked_atom=follow.asked_atom,
            answered_atom=str(asked),
            reading=reading,
            trace=follow.trace,
            plan=follow.plan,
            grounded=follow.grounded,
            grounding_errors=follow.grounding_errors,
        )

    # ------------------------------------------------------------------
    # 主張ターン
    # ------------------------------------------------------------------

    def _next_start_id(self) -> int:
        """次のターンで使う文IDの開始番号。

        converter は事実と規則を **同じ開始番号** から別カウンタで振る
        （`fact_id = rule_id = start_id`）。したがってターンを跨ぐときは
        既存の事実数だけでなく規則数・質問数も足して越えなければ、
        2ターン目の規則が R1 と衝突する。多めに取っても害はない。
        """
        return (
            len(self.state.facts)
            + len(self.state.rules)
            + len(self.state.pending_queries)
            + 1
        )

    def _read_statement(self, text: str) -> Turn:
        try:
            converted = natural_to_jir_result(text, start_id=self._next_start_id())
        except (NlpConversionError, TokenizeError) as e:
            return Turn(
                kind=TURN_ERROR,
                text=f"入力エラー:\n自然文をJIRへ変換できません: {e}",
                input=text,
                error=str(e),
            )
        except Exception as e:
            # 規則ブリッジは構文的に不正な JIR を出すことがある（G3 の既知の弱さ）。
            # 対話ループはそこで落ちてはならない。明示的なエラーターンにして続行する。
            return Turn(
                kind=TURN_ERROR,
                text=f"入力エラー:\n変換結果がJIRとして不正: {e}",
                input=text,
                error=str(e),
            )

        if converted.holes:
            return Turn(
                kind=TURN_CLARIFY,
                text=render_hole_questions(converted.holes),
                input=text,
                jir=converted.jir,
            )

        try:
            from ..jir.parser import parse_document
            from ..jir.validator import assert_valid

            document = parse_document(converted.jir)
            assert_valid(
                document, self.state.known_ids, self.state.known_rule_ids
            )
            self.state.add_document(document)
        except Exception as e:
            return Turn(
                kind=TURN_ERROR,
                text=f"入力エラー:\n{e}",
                input=text,
                jir=converted.jir,
                error=str(e),
            )

        follow = self._advance()
        if follow is None:
            return Turn(
                kind=TURN_ACKNOWLEDGED,
                text="受理した。",
                input=text,
                jir=converted.jir,
            )
        return Turn(
            kind=follow.kind,
            text=follow.text,
            input=text,
            jir=converted.jir,
            asked_atom=follow.asked_atom,
            trace=follow.trace,
            plan=follow.plan,
            grounded=follow.grounded,
            grounding_errors=follow.grounding_errors,
        )

    # ------------------------------------------------------------------
    # 推論と問いの選択
    # ------------------------------------------------------------------

    def _advance(self) -> Turn | None:
        """未解決の質問を再評価し、回答か次の問いを作る。

        質問が無ければ None。
        """
        if not self.state.pending_queries:
            return None

        inference = self.state.infer()
        query = self.state.pending_queries[0]
        result = inference.query(query.atom)

        if result.value is not TruthValue.UNKNOWN:
            answer = f"{query.stmt_id} への回答:\n{render_query_result(result)}"
            self.state.resolve_query(query)
            grounded, errors = _check_grounding(answer, result.trace)
            return Turn(
                kind=TURN_ANSWER,
                text=answer,
                trace=trace_to_records(result.trace),
                grounded=grounded,
                grounding_errors=errors,
            )

        if not result.missing:
            return Turn(
                kind=TURN_ANSWER,
                text=f"{query.stmt_id} への回答:\n{render_query_result(result)}",
                trace=trace_to_records(result.trace),
            )

        plan = plan_inquiry(
            query.atom,
            self.state.facts,
            self.state.rules,
            self.state.priorities,
            affinity=self.affinity,
        )
        best = plan.first
        if best is None:
            return None

        self.asked = best.atom
        self.asked_history.append(str(best.atom))
        ordering_step: TraceStep = plan.to_trace_step()
        text = (
            f"{query.stmt_id} は現時点では未確定。\n"
            f"未知の前提は {plan.dimension} 件。\n\n"
            f"質問: {best.atom} は成り立つか？\n"
            f"（{best.reason()}）"
        )
        return Turn(
            kind=TURN_QUESTION,
            text=text,
            asked_atom=str(best.atom),
            trace=trace_to_records(tuple(result.trace) + (ordering_step,)),
            plan=plan,
        )


def _check_grounding(answer: str, trace: tuple[TraceStep, ...]) -> tuple[bool, tuple[str, ...]]:
    """回答が Trace に含まれる内容だけを述べているかを機械的に検査する。

    決定的レンダラは Trace の describe() をそのまま並べるため、
    回答の「根拠:」行はすべて Trace 由来でなければならない。
    """
    errors: list[str] = []
    if "根拠:" not in answer:
        return True, ()

    described = {step.describe() for step in trace}
    # InquiryOrdering は複数行なので、行ごとにも照合できるようにする
    for step in trace:
        if isinstance(step, InquiryOrdering):
            described.update(step.describe().splitlines())

    body = answer.split("根拠:", 1)[1]
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # 「  1. <本文>」の連番を落として比較する
        content = stripped.split(". ", 1)[-1] if ". " in stripped else stripped
        if not any(content in item or item in content for item in described):
            errors.append(f"Trace にない根拠: {content}")
    return not errors, tuple(errors)
