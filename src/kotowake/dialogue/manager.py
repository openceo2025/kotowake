"""対話ループ: JIRテキスト入力 → 状態更新 → 推論 → 日本語IR応答。

M2 以降、自然文入力はまず nlp 層（規則ベース→小型NN）で JIR に変換されてから
ここに入る。manager は JIR しか受け取らない — この境界が「LLM は翻訳者であって
推論者ではない」を構造として強制する。
"""

from __future__ import annotations

from ..jir.parser import JirParseError, parse_document
from ..jir.renderer import render_acknowledgement, render_query_result
from ..jir.validator import JirValidationError, assert_valid
from ..logic.truth_values import TruthValue
from .state import DialogueState


class DialogueManager:
    def __init__(self) -> None:
        self.state = DialogueState()

    def process(self, jir_text: str) -> str:
        """1ターン分の JIR テキストを処理し、日本語IR応答を返す。

        入力の構文・検証エラーはそのまま明示的に返す（低文脈・明示的）。
        """
        try:
            doc = parse_document(jir_text)
            assert_valid(doc, self.state.known_ids, self.state.known_rule_ids)
        except (JirParseError, JirValidationError) as e:
            return f"入力エラー:\n{e}"

        self.state.add_document(doc)

        if not self.state.pending_queries:
            return render_acknowledgement(doc)

        result = self.state.infer()
        responses: list[str] = []
        for query in list(self.state.pending_queries):
            qr = result.query(query.atom)
            responses.append(f"{query.stmt_id} への回答:\n{render_query_result(qr)}")
            if qr.value is not TruthValue.UNKNOWN:
                self.state.resolve_query(query)
        return "\n\n".join(responses)
