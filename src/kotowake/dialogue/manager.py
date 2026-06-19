"""対話ループ: JIRテキスト入力 → 状態更新 → 推論 → 日本語IR応答。

M2 以降、自然文入力はまず nlp 層（規則ベース→小型NN）で JIR に変換されてから
ここに入る。manager は JIR しか受け取らない — この境界が「LLM は翻訳者であって
推論者ではない」を構造として強制する。

process() は入力を自動判定する:
- JIR キーワード（事実/規則/例外/優先/質問/#）で始まる → JIR として処理
- それ以外 → 自然日本語として NLP→JIR 変換してから処理
"""

from __future__ import annotations

import re

from ..jir.parser import JirParseError, parse_document
from ..jir.renderer import render_acknowledgement, render_query_result
from ..jir.validator import JirValidationError, assert_valid
from ..logic.truth_values import TruthValue
from .questions import render_contradiction_clarification, render_hole_questions
from .state import DialogueState

# 自然文判定: 先頭行が JIR キーワードか
_JIR_KEYWORD_RE = re.compile(r"^\s*(事実|規則|例外|優先|質問|#|\s*$)")


class DialogueManager:
    def __init__(self) -> None:
        self.state = DialogueState()

    def add(self, jir_text: str) -> str:
        """JIR facts/rules/prioritiesを状態に追加する。"""
        return self._process_jir(jir_text, update=False)

    def query(self, jir_text: str) -> str:
        """JIR queryを状態に追加し、現在の状態で評価する。"""
        return self._process_jir(jir_text, update=False)

    def update(self, jir_text: str) -> str:
        """同じIDのJIR statementsを置換してから再評価する。"""
        return self._process_jir(jir_text, update=True)

    def process(self, text: str) -> str:
        """1ターン分の入力を処理し、日本語IR応答を返す。

        JIR テキストまたは自然日本語を受け付ける。
        自然日本語の場合はまず NLP 層で JIR に変換する。
        入力の構文・検証エラーはそのまま明示的に返す（低文脈・明示的）。
        """
        # 自然文の自動判定
        if not _JIR_KEYWORD_RE.match(text):
            return self.process_natural(text)

        return self._process_jir(text, update=False)

    def _process_jir(self, text: str, *, update: bool) -> str:
        try:
            doc = parse_document(text)
            if update:
                assert_valid(doc, known_rule_ids=self.state.known_rule_ids)
            else:
                assert_valid(doc, self.state.known_ids, self.state.known_rule_ids)
        except (JirParseError, JirValidationError) as e:
            return f"入力エラー:\n{e}"

        if update:
            self.state.update_document(doc)
        else:
            self.state.add_document(doc)

        if not self.state.pending_queries:
            return render_acknowledgement(doc)

        result = self.state.infer()
        responses: list[str] = []
        for query in list(self.state.pending_queries):
            qr = result.query(query.atom)
            response = f"{query.stmt_id} への回答:\n{render_query_result(qr)}"
            clarification = render_contradiction_clarification(qr)
            if clarification:
                response = f"{response}\n\n{clarification}"
            responses.append(response)
            if qr.value not in {TruthValue.UNKNOWN, TruthValue.CONTRADICTION}:
                self.state.resolve_query(query)
        return "\n\n".join(responses)

    def process_natural(self, text: str, start_id: int | None = None) -> str:
        """自然日本語テキストを処理する。

        NLP 層で JIR に変換した後、通常の推論パイプラインに流す。

        Args:
            text: 自然日本語文。
            start_id: 自動生成する事実IDの開始番号。None の場合は
                      現在の状態に基づいて自動計算。
        """
        from ..nlp.converter import NlpConversionError, natural_to_jir_result
        from ..nlp.tokenizer import TokenizeError

        if start_id is None:
            start_id = len(self.state.facts) + 1

        try:
            result = natural_to_jir_result(text, start_id=start_id)
        except (NlpConversionError, TokenizeError) as e:
            return f"入力エラー:\n自然文をJIRへ変換できません: {e}"
        if result.holes:
            return render_hole_questions(result.holes)
        return self.process(result.jir)
