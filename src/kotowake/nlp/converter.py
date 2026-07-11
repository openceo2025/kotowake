"""規則ベース自然日本語 → JIR 変換パイプライン (Phase B expanded).

M2 の主エントリポイント: natural_to_jir()。
パイプライン:
  自然文 → 文分割 → 文種別判定 → 各文:
    1. 形態素解析 (tokenizer)
    2. 質問文検出 (か？/か。)
    3. 条件文検出 (〜ば/〜たら/〜なら/〜場合/〜とき)
    4. 例外文検出 (ただし/ただ/一方で/例外として)
    5. 優先宣言検出
    6. 分裂文検出・正規化 (〜のは〜だ → 正準語順)
    7. 文末接尾パターン除去 (split_suffix)
    8. コア領域から述語特定 + 引数抽出 (助詞→役割写像)
    9. 接尾領域から演算子パターンマッチ → 真理値決定
   10. JIR リテラル生成
  → JIR テキスト

Phase B で扱える文型:
  - 単純平叙文（〜が〜を〜する。）
  - 否定文（〜わけではない / 〜ない / 〜ていない / 〜なかった）
  - 不確実文（〜とは限らない。）
  - 分裂文（〜のは〜だ。）
  - 推定文（〜かもしれない / 〜に違いない / 〜だろう / 〜と考えにくい）
  - 質問文（〜か？ / 〜か。）
  - コピュラ（AはBである → B(主体=A)）
  - 条件文（〜ば / 〜たら / 〜なら / 〜場合 / 〜とき / ならば → 規則）
  - 例外文（ただし / ただ / 一方で / 例外として → 例外規則）
  - 優先宣言（優先: R2 > R1 / 〜を優先する）

Phase B で未対応（明示的にスキップ）:
  - 変数規則（?X を含む規則）→ L3
  - 量化（存在/全称/だけ/しか）→ L4
  - 閉世界/未証明 → L5
  - 制約（以下/以上/以前/以後/含む/少なくとも等）→ L6
  - 省略補完（ゼロ代名詞）→ residual
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

from ..logic.truth_values import TruthValue
from .operator_stack import (
    split_suffix,
    parse_operators,
    warn_unknown_suffix,
)
from .particle_map import (
    ParticleMappingError,
    is_case_particle,
    is_topic_or_focus,
    particle_to_role,
)
from .tokenizer import Token, tokenize

_SENTENCE_BOUNDARY = re.compile(r"[。！？]")

# 述語として扱う品詞
_PREDICATE_POS = frozenset({"動詞", "形容詞", "形状詞"})
_ARG_VALUE_POS = frozenset({"名詞", "代名詞", "数詞", "接頭辞", "接尾辞"})
_ARGUMENT_PARTICLE_SURFACES = frozenset({"まで"})

# ── 質問文パターン ──
_QUESTION_END = re.compile(r"か[？?。]?$")
_QUESTION_PLAIN = re.compile(r"(か|かな|かい)\s*[？?。]?$")

# ── 条件文解析: トークンベース ──
#
# 条件文のパターン:
#   [条件部の引数] + [条件部の述語語幹] + ば/たら + [帰結部（完全な文）]
#
# 例: 仕様変更がなければ納期短縮できる
#   → 条件: 仕様変更(が) + 無い(=偽) → 仕様変更() = 偽
#   → 帰結: 納期短縮できる → 納期短縮(可能) = 真

# 条件接続詞として使われる接続助詞
_COND_PARTICLES = frozenset({"ば", "たら", "なら", "と"})

# 「ならば」は なら(助動詞) + ば(接続助詞) と分割されることがある
_COND_AUX_PARTICLES = frozenset({"ば", "たら"})

# ── 例外標識 ──
_EXCEPTION_MARKERS = ("ただし", "ただ、", "ただ", "一方で", "例外として", "もっとも、")

# ── 否定推量パターン (〜ないだろう/〜ないはず) ──


class NlpConversionError(Exception):
    """自然文→JIR 変換が構造的に不可能な場合。"""
    pass


class SentenceKind(Enum):
    FACT = auto()       # 事実文
    QUERY = auto()      # 質問文
    RULE = auto()       # 条件規則
    EXCEPTION = auto()  # 例外規則
    PRIORITY = auto()   # 優先宣言


@dataclass(frozen=True)
class ClassifiedSentence:
    kind: SentenceKind
    text: str                      # 条件標識・質問マーカー除去済みのテキスト
    original_text: str = ""        # 元のテキスト
    cond_text: str = ""            # 条件部のJIRリテラル（RULE/EXCEPTIONの場合）
    conc_text: str = ""            # 帰結部のJIRリテラル（RULE/EXCEPTIONの場合）
    cond_negated: bool = False     # 条件部が否定か（なければ → 偽）
    priority_rules: tuple[str, str] = ("", "")  # (high, low) for PRIORITY


@dataclass(frozen=True)
class ConversionResult:
    jir: str
    holes: tuple[Any, ...] = ()

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "jir": self.jir,
            "holes": [
                hole.to_jsonable() if hasattr(hole, "to_jsonable") else hole
                for hole in self.holes
            ],
        }


# ══════════════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════════════


def natural_to_jir_result(text: str, start_id: int = 1) -> ConversionResult:
    """自然日本語を JIR と省略 hole proposal に変換する。"""
    jir = natural_to_jir(text, start_id=start_id)
    if not jir:
        return ConversionResult(jir)
    from .holes import propose_holes_from_jir

    return ConversionResult(jir, propose_holes_from_jir(jir))


def natural_to_jir(text: str, start_id: int = 1) -> str:
    """自然日本語テキストを JIR テキストに変換する。

    Args:
        text: 自然日本語（単文または複文。句点区切り）。
        start_id: 最初のID番号。事実・規則は別カウンタで管理。

    Returns:
        JIR テキスト。空入力の場合は空文字列。
    """
    text = text.strip()
    if not text:
        return ""

    sentences = _split_sentences(text)
    if not sentences:
        sentences = [text]

    # 文種別の判定
    classified = _classify_sentences(sentences)

    lines: list[str] = []
    fact_id = start_id
    rule_id = start_id

    for cs in classified:
        if cs.kind == SentenceKind.PRIORITY:
            high, low = cs.priority_rules
            if high and low:
                lines.append(f"優先: {high} > {low}")
            continue

        if cs.kind in (SentenceKind.RULE, SentenceKind.EXCEPTION):
            # 条件文 → 規則 / 例外
            kind_str = "例外" if cs.kind == SentenceKind.EXCEPTION else "規則"
            cond_val = "偽" if cs.cond_negated else "真"
            lines.append(
                f"{kind_str} R{rule_id}: もし {cs.cond_text} = {cond_val} ならば {cs.conc_text} = 真"
            )
            rule_id += 1
            continue

        # FACT / QUERY: 文をパース
        parsed = _sentence_to_literal(cs.text)
        if parsed is None:
            lines.append(f"# 警告: 文の解析に失敗: {cs.text!r}")
            continue
        jir_literal, truth_val = parsed

        if cs.kind == SentenceKind.QUERY:
            lines.append(f"質問 Q{fact_id}: {jir_literal} = ?")
            fact_id += 1
        else:
            lines.append(f"事実 F{fact_id}: {jir_literal} = {truth_val}")
            fact_id += 1

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# Sentence classification
# ══════════════════════════════════════════════════════════════════════════════


def _classify_sentences(sentences: list[str]) -> list[ClassifiedSentence]:
    """文の種別を判定する。"""
    result: list[ClassifiedSentence] = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        cs = _classify_one(sentence)
        if cs is not None:
            result.append(cs)
    return result


def _classify_one(sentence: str) -> ClassifiedSentence | None:
    """1文の種別を判定する。"""
    original = sentence

    # 優先宣言: 「〜が優先する」「〜を優先」「優先: R2 > R1」
    priority = _try_parse_priority(sentence)
    if priority is not None:
        return priority

    # 例外標識
    exc = _try_parse_exception(sentence)
    if exc is not None:
        return exc

    # 条件文
    rule = _try_parse_conditional(sentence)
    if rule is not None:
        return rule

    # 質問文
    query_text = _strip_question_marker(sentence)
    if query_text is not None:
        return ClassifiedSentence(
            kind=SentenceKind.QUERY,
            text=query_text,
            original_text=original,
        )

    return ClassifiedSentence(
        kind=SentenceKind.FACT,
        text=sentence,
        original_text=original,
    )


def _try_parse_priority(text: str) -> ClassifiedSentence | None:
    """優先宣言のパースを試みる。

    パターン:
      - 「R2はR1より優先する」
      - 「R2がR1より優先される」
      - 「R2 > R1」
      - 「例外規則を優先する」(→ R1/R2 は文脈依存のためスキップ)
    """
    # 明示的な優先宣言: 「R2がR1より優先」
    m = re.search(r"(R\d+)\s*(?:は|が)\s*(R\d+)\s*より\s*優先", text)
    if m:
        return ClassifiedSentence(
            kind=SentenceKind.PRIORITY,
            text="",
            priority_rules=(m.group(1), m.group(2)),
        )

    # 「R2 > R1」
    m = re.search(r"(R\d+)\s*>\s*(R\d+)", text)
    if m:
        return ClassifiedSentence(
            kind=SentenceKind.PRIORITY,
            text="",
            priority_rules=(m.group(1), m.group(2)),
        )

    return None


def _try_parse_exception(text: str) -> ClassifiedSentence | None:
    """例外文のパースを試みる。

    パターン:
      - 「ただし〜。」
      - 「ただ、〜。」
      - 「一方で〜。」
      - 「例外として〜。」
      - 「もっとも、〜。」
    """
    for marker in _EXCEPTION_MARKERS:
        if text.startswith(marker):
            body = text[len(marker):].strip().rstrip("。！？")
            if not body:
                return None
            # 例外文の中に条件構造があるか
            rule = _try_parse_conditional(body)
            if rule is not None:
                return ClassifiedSentence(
                    kind=SentenceKind.EXCEPTION,
                    text="",
                    original_text=text,
                    cond_text=rule.cond_text,
                    conc_text=rule.conc_text,
                )
            # 条件標識がない場合: 例外文全体を条件として扱う
            return ClassifiedSentence(
                kind=SentenceKind.EXCEPTION,
                text="",
                original_text=text,
                cond_text=body,
                conc_text="",  # 規則と結論を共有（前の規則から引き継ぎ）
            )
    return None


def _try_parse_conditional(text: str) -> ClassifiedSentence | None:
    """トークンベースで条件文のパースを試みる。

    条件文の構造:
      [条件部の引数] + [条件部の述語語幹] + ば/たら + [帰結部]

    アルゴリズム:
      1. トークン化
      2. 接続助詞「ば」または助動詞「たら」を探索
      3. 接続詞の直前の動詞/形容詞が条件部の述語
      4. 接続詞より前の残りが条件部の引数
      5. 接続詞より後が帰結部
    """
    tokens = tokenize(text)
    if not tokens:
        return None

    # 接続助詞「ば」または条件の「たら」を探す
    cond_idx = -1
    for i, tok in enumerate(tokens):
        if tok.pos_detail == "接続助詞" and tok.surface in _COND_AUX_PARTICLES:
            cond_idx = i
            break
        # 「たら」は助動詞扱いの場合もある
        if tok.surface == "たら" and tok.pos == "助動詞":
            cond_idx = i
            break
        # 「なら」単独 / 「ならば」
        if tok.surface in ("なら", "ならば") and i < len(tokens) - 1:
            cond_idx = i
            break
        # 「場合」: 〜た場合 / 〜る場合 → 接続詞として扱う
        if tok.surface == "場合" and tok.pos == "名詞":
            # 場合 の前の助動詞(た/る)+名詞(場合) → cond_idx = 場合のトークン位置
            cond_idx = i
            break
        # 「とき」: 〜たとき / 〜するとき → 接続詞として扱う
        if tok.surface == "とき" and tok.pos == "名詞":
            cond_idx = i
            break

    if cond_idx < 1:
        return None

    # 条件部の述語インデックスを決定
    cond_pred_index = cond_idx - 1
    cond_marker = tokens[cond_idx]

    # 「場合」「とき」: パターンは [述語] + た/る + 場合/とき
    if cond_marker.surface in ("場合", "とき") and tokens[cond_pred_index].pos == "助動詞":
        if cond_idx >= 2:
            cond_pred_index = cond_idx - 2
        else:
            return None

    cond_pred_token = tokens[cond_pred_index]

    # 条件部の引数: 述語より前の全トークン
    cond_arg_tokens = tokens[:cond_pred_index]

    # 条件部の述語基本形から真理値を決定
    cond_pred_lemma = cond_pred_token.normalized

    # 否定述語の判定
    negated = cond_pred_lemma in ("無い", "ない") or cond_pred_token.surface in (
        "なけれ", "なければ", "なく"
    )

    # 条件部のJIRリテラルを構築
    cond_result = _build_cond_literal(cond_arg_tokens, cond_pred_lemma, negated)
    if cond_result is None or cond_result[0] is None:
        return None
    cond_literal, cond_is_negated = cond_result

    # 帰結部: 接続詞より後のトークン
    conc_tokens = tokens[cond_idx + 1:]
    if not conc_tokens:
        return None

    conc_result = _sentence_to_literal_from_tokens(conc_tokens)
    if conc_result is None:
        return None
    conc_literal, _ = conc_result  # 帰結部の真理値は常に真扱い

    return ClassifiedSentence(
        kind=SentenceKind.RULE,
        text="",
        original_text=text,
        cond_text=cond_literal,
        conc_text=conc_literal,
        cond_negated=cond_is_negated,
    )


def _build_cond_literal(
    arg_tokens: list[Token],
    pred_lemma: str,
    negated: bool,
) -> tuple[str | None, bool]:
    """条件部のトークン列から (JIRリテラル, is_negated) を構築する。

    条件部の述語基本形と引数から、JIRリテラルを生成する。
    「なければ」→ 否定、「あれば」→ 肯定、「すれば」→ 肯定 等。
    ただし「であれば」はコピュラ条件なので引数のみで述語を作る。
    また「ある/有る」が単独の述語の場合は「〜あり()」とする。
    """
    # 引数を抽出
    args: dict[str, str] = {}
    topic_values: list[str] = []
    for i, tok in enumerate(arg_tokens):
        if _is_argument_particle(tok):
            value = _find_value_before_particle(arg_tokens, i)
            if value is not None:
                try:
                    role = particle_to_role(tok.surface, value=value[0], pos_detail=value[1])
                except ParticleMappingError:
                    continue
                if role not in args:
                    args[role] = value[0]
        elif tok.surface in ("は", "も") and tok.pos == "助詞":
            value = _find_value_before_particle(arg_tokens, i)
            if value is not None:
                topic_values.append(value[0])

    for value in topic_values:
        if "主体" not in args:
            args["主体"] = value

    # 述語に基づいてリテラル構築
    if pred_lemma in ("無い", "ない"):
        # 否定条件: 「Aがなければ」→ A() = 偽, 「AがなければB」→ もし A()=偽 ならば B
        if args:
            subject = args.get("主体", list(args.values())[0])
            return f"{subject}()", True
        nouns = [t.surface for t in arg_tokens if t.pos == "名詞"]
        if nouns:
            return f"{''.join(nouns)}()", True
        return None, False

    elif pred_lemma in ("有る", "ある"):
        # 存在条件: 「Aがあれば」→ Aあり()
        # ただし「Aであれば」(コピュラ経由) の場合は A()
        # 「であれば」は「で(助動詞-だ) + あれ(動詞-有る) + ば」
        has_copula = any(t.surface == "で" and t.pos == "助動詞" for t in arg_tokens)
        if has_copula:
            # 「Aであれば」→ A()
            if args:
                subject = args.get("主体", list(args.values())[0])
                return f"{subject}()", False
            nouns = [t.surface for t in arg_tokens if t.pos == "名詞"]
            if nouns:
                return f"{''.join(nouns)}()", False
            return None, False
        else:
            # 「Aがあれば」→ Aあり()
            if args:
                subject = args.get("主体", list(args.values())[0])
                return f"{subject}あり()", False
            nouns = [t.surface for t in arg_tokens if t.pos == "名詞"]
            if nouns:
                return f"{''.join(nouns)}あり()", False
            return None, False

    elif pred_lemma in ("為る", "する"):
        # サ変動詞条件: 直前の名詞 + する
        nouns = [t.surface for t in arg_tokens if t.pos == "名詞"]
        if nouns:
            pred = f"{nouns[-1]}する"
            role_strs = ", ".join(f"{k}={v}" for k, v in sorted(args.items()))
            if role_strs:
                return f"{pred}({role_strs})", False
            return f"{pred}()", False
        return "する()", False

    elif pred_lemma in ("出来る", "できる"):
        # 可能条件（まれ）: 直前の名詞 + (可能)
        nouns = [t.surface for t in arg_tokens if t.pos == "名詞"]
        if nouns:
            return f"{nouns[-1]}(可能)", False
        return None, False

    else:
        # 一般動詞
        role_strs = ", ".join(f"{k}={v}" for k, v in sorted(args.items()))
        if role_strs:
            return f"{pred_lemma}({role_strs})", False
        return f"{pred_lemma}()", False


def _sentence_to_literal_from_tokens(tokens: list[Token]) -> tuple[str, str] | None:
    """トークン列から (JIRリテラル, 真理値文字列) を構築する。

    特別処理:
      - 「Xできる」→ X(可能)
      - 「Xは可能」→ X(可能)
      - 「Xする」→ Xする(args)
    """
    if not tokens:
        return None

    content = [t for t in tokens if t.pos != "補助記号"]
    if not content:
        return None

    # 「Xできる」パターン: 名詞列 + できる(出来る)
    # ただし「Xすることができる」は split_suffix で こと+が+できる → 可能 に分解するため
    # ここでは素通りさせる（でないと引数が述語名に埋まってしまう）
    if len(content) >= 2 and content[-1].normalized in ("出来る", "できる"):
        if not (
            len(content) >= 4
            and content[-2].surface == "が"
            and content[-3].normalized == "事"
        ):
            nouns = [t.surface for t in content[:-1] if t.pos in ("名詞", "形状詞")]
            if nouns:
                return f"{''.join(nouns)}(可能)", "真"

    # 「Xは可能」パターン
    if len(content) >= 2 and content[-1].surface == "可能" and content[-1].pos == "形状詞":
        nouns = [t.surface for t in content[:-1] if t.pos in ("名詞", "形状詞")]
        wa_idx = next((i for i, t in enumerate(content) if t.surface == "は"), -1)
        if wa_idx > 0:
            pred_parts = [t.surface for t in content[:wa_idx] if t.pos in ("名詞", "形状詞")]
            if pred_parts:
                return f"{''.join(pred_parts)}(可能)", "真"
        elif nouns:
            return f"{''.join(nouns)}(可能)", "真"

    # 通常の文解析
    core_tokens, suffix_tokens = split_suffix(content)

    pred_index = _find_predicate_index(core_tokens)
    if pred_index is None and suffix_tokens:
        # 接尾が否定/推定で、コアに述語がない場合: 最後の名詞を述語として扱う
        operator = parse_operators(suffix_tokens)
        if operator.truth_result in (TruthValue.FALSE, TruthValue.PRESUMED_TRUE, TruthValue.PRESUMED_FALSE):
            nouns = [t for t in core_tokens if t.pos == "名詞"]
            if nouns:
                pred = "".join(t.surface for t in nouns)
                return _build_literal(pred, {}, operator.modality), str(operator.truth_result)
        return None

    if pred_index is None:
        return None

    predicate = _predicate_from_tokens(core_tokens, pred_index)
    args = _extract_arguments(core_tokens, pred_index)

    operator = parse_operators(suffix_tokens)
    return _build_literal(predicate, args, operator.modality), str(operator.truth_result)


def _strip_question_marker(text: str) -> str | None:
    """質問文の検出と質問マーカーの除去。

    パターン: 文末が「か？」「か。」「かな？」「かい？」
    マッチした場合、マーカーを除去した本文を返す。
    マッチしない場合は None（質問文ではない）。
    """
    # 文末の質問マーカーをチェック
    if not text.rstrip("。！？").endswith("か"):
        # 「か」で終わらない → 質問ではない
        return None

    # か？ / か。 / か で終わる
    stripped = _QUESTION_END.sub("", text).strip()
    if stripped and stripped != text:
        return stripped

    # かな？/かい？
    stripped2 = _QUESTION_PLAIN.sub("", text).strip()
    if stripped2 and stripped2 != text:
        return stripped2

    return None


# ══════════════════════════════════════════════════════════════════════════════
# Single-sentence → JIR literal
# ══════════════════════════════════════════════════════════════════════════════


def _sentence_to_literal(text: str) -> tuple[str, str] | None:
    """1文を (JIRリテラル, 真理値文字列) に変換する。

    Returns:
        (JIRリテラル, 真理値) のタプル。例: ("提出する(主体=佐藤, 対象=報告書)", "真")。
        解析できない場合は None。
    """
    text = text.strip()
    if not text:
        return None

    tokens = tokenize(text)
    if not tokens:
        return None

    # 分裂文の前処理
    tokens = _normalize_cleft_if_needed(tokens)

    # 全トークンの補助記号除去
    content = [t for t in tokens if t.pos != "補助記号"]
    if not content:
        return None

    # まずコピュラを試す（文末がだ/です/であるの場合のみ）
    if content and _is_copula_end(content[-1]):
        lit = _try_copula(content)
        if lit is not None:
            return lit, "真"

    # トークンベースのパーサに委譲
    return _sentence_to_literal_from_tokens(content)


def _try_copula(tokens: list[Token]) -> str | None:
    """コピュラ文「AはBである」をパースする。

    「AはBだ」「AはBです」「AはBである」→ B(主体=A)
    「AとBはCである」→ C(主体=A, 共同=B)
    """
    if len(tokens) < 3:
        return None

    # 文末が「だ」「です」「である」
    last = tokens[-1]
    if not (_is_copula_end(last)):
        # Maybe the suffix split already removed it; try to detect from original tokens
        pass

    # パターン: 名詞 + は/が + 名詞 + だ/です/である
    # または: 名詞 + は/が + 名詞
    subject_value: str | None = None
    predicate_value: str | None = None
    found_wa = False

    for i, tok in enumerate(tokens):
        if tok.surface in ("は", "が") and tok.pos == "助詞":
            if i > 0 and tokens[i - 1].pos in _ARG_VALUE_POS:
                subject_value = _extract_np_before(tokens, i)
            found_wa = True
        elif found_wa and tok.pos in _ARG_VALUE_POS:
            # 述語名詞を収集
            if predicate_value is None:
                predicate_value = tok.surface
            else:
                predicate_value += tok.surface
        elif _is_copula_end(tok):
            # だ/です/である に到達 → 前の名詞が述語
            break

    if subject_value and predicate_value:
        predicate_value = predicate_value.rstrip("だですである")
        return f"{predicate_value}(主体={subject_value})"

    return None


def _is_copula_end(tok: Token) -> bool:
    """文末がコピュラ（だ/です/である）かを判定する。

    注意: ようだ/べきだ/はずだ 等の「だ」はコピュラではなく助動詞の一部のため除外。
    """
    return (
        tok.pos == "助動詞"
        and tok.surface in ("です", "である")
    )


def _extract_np_before(tokens: list[Token], idx: int) -> str:
    """トークン列 idx の前から名詞句を抽出する。"""
    if idx == 0:
        return ""
    end = idx - 1
    while end >= 0 and tokens[end].pos in _ARG_VALUE_POS:
        end -= 1
    start = end + 1
    parts = [tokens[j].surface for j in range(start, idx)]
    return "".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
# Core parsing (shared)
# ══════════════════════════════════════════════════════════════════════════════


def _split_sentences(text: str) -> list[str]:
    """文境界で分割する。句点を含めたまま分割する。"""
    result: list[str] = []
    idx = 0
    for m in _SENTENCE_BOUNDARY.finditer(text):
        start = idx
        end = m.end()
        result.append(text[start:end])
        idx = end
    if idx < len(text):
        remainder = text[idx:].strip()
        if remainder:
            result.append(remainder)
    return result


def _find_predicate_index(tokens: list[Token]) -> int | None:
    """コア領域から述語の位置を右から探す。

    優先順: 動詞 > 形容詞 > 形状詞。
    形状詞は動詞・形容詞が見つからない場合のみ述語として採用する。
    """
    # まず動詞・形容詞を探す
    for i in range(len(tokens) - 1, -1, -1):
        if tokens[i].pos in ("動詞", "形容詞"):
            return i
    # 見つからなければ形状詞を探す
    for i in range(len(tokens) - 1, -1, -1):
        if tokens[i].pos == "形状詞":
            return i
    return None


def _predicate_from_tokens(tokens: list[Token], pred_index: int) -> str:
    """述語基本形を返す。サ変名詞 + する は一つの述語に戻す。"""
    predicate = tokens[pred_index].normalized
    if predicate in {"為る", "する"} and pred_index > 0:
        prev = tokens[pred_index - 1]
        if prev.pos == "名詞":
            return f"{prev.surface}する"
    return predicate


def _is_argument_particle(token: Token) -> bool:
    return is_case_particle(token.pos, token.pos_detail) or (
        token.pos == "助詞" and token.surface in _ARGUMENT_PARTICLE_SURFACES
    )


def _extract_arguments(
    tokens: list[Token], pred_index: int
) -> dict[str, str]:
    """述語より前のトークン列から、格助詞でマークされた引数を抽出する。"""
    args: dict[str, str] = {}
    topic_values: list[str] = []
    for i in range(pred_index):
        tok = tokens[i]
        if _is_argument_particle(tok):
            value = _find_value_before_particle(tokens, i)
            if value is None:
                continue
            try:
                role = particle_to_role(
                    tok.surface,
                    value=value[0],
                    pos_detail=value[1],
                )
            except ParticleMappingError:
                continue

            if role not in args:
                args[role] = value[0]
        elif tok.surface in {"は", "も"} and tok.pos == "助詞":
            value = _find_value_before_particle(tokens, i)
            if value is not None:
                topic_values.append(value[0])

    for value in topic_values:
        if "主体" not in args:
            args["主体"] = value
        elif "対象" not in args and value != args["主体"]:
            args["対象"] = value

    return args


def _find_value_before_particle(
    tokens: list[Token], particle_index: int
) -> tuple[str, str] | None:
    """格助詞の直前にあり、値として適格なトークンを探す。"""
    if particle_index == 0:
        return None

    end = particle_index - 1
    prev = tokens[end]

    if is_topic_or_focus(prev.surface) and particle_index >= 2:
        end = particle_index - 2
        prev = tokens[end]

    if prev.pos not in _ARG_VALUE_POS:
        return None

    start = end
    while start > 0 and tokens[start - 1].pos in _ARG_VALUE_POS:
        start -= 1

    return "".join(token.surface for token in tokens[start : end + 1]), prev.pos_detail


def _detect_cleft(tokens: list[Token]) -> bool:
    """分裂文（〜のは〜だ）の検出。"""
    if len(tokens) < 5:
        return False

    for i in range(len(tokens) - 4, -1, -1):
        if (
            tokens[i].pos_detail == "準体助詞"
            and tokens[i].surface == "の"
            and i + 3 < len(tokens)
            and tokens[i + 1].pos_detail == "係助詞"
            and tokens[i + 1].surface == "は"
            and tokens[i + 2].pos == "名詞"
            and tokens[i + 3].pos == "助動詞"
            and tokens[i + 3].surface in ("だ", "です")
        ):
            if i > 0 and tokens[i - 1].surface == "た" and tokens[i - 1].pos == "助動詞":
                return True
    return False


def _normalize_cleft_if_needed(tokens: list[Token]) -> list[Token]:
    """分裂文を正準語順に正規化する。"""
    if not _detect_cleft(tokens):
        return tokens

    cleft_no_index = -1
    for i in range(len(tokens)):
        if (
            tokens[i].pos_detail == "準体助詞"
            and tokens[i].surface == "の"
            and i + 3 < len(tokens)
            and tokens[i + 1].pos_detail == "係助詞"
            and tokens[i + 1].surface == "は"
            and tokens[i + 2].pos == "名詞"
            and tokens[i + 3].pos == "助動詞"
            and tokens[i + 3].surface in ("だ", "です")
        ):
            if i > 0 and tokens[i - 1].surface == "た" and tokens[i - 1].pos == "助動詞":
                cleft_no_index = i
                break

    if cleft_no_index < 0:
        return tokens

    focus_noun = tokens[cleft_no_index + 2]
    left_tokens = list(tokens[:cleft_no_index])

    ga_token = Token(surface="が", normalized="が", pos="助詞", pos_detail="格助詞")

    new_tokens = [focus_noun, ga_token] + left_tokens
    return new_tokens


def _build_literal(
    predicate: str,
    args: dict[str, str],
    modality: str | None = None,
) -> str:
    """JIR リテラル文字列を生成する。"""
    sorted_args = sorted(args.items())
    arg_strs = [f"{role}={value}" for role, value in sorted_args]
    if modality is not None:
        arg_strs.append(modality)
    if not arg_strs:
        return f"{predicate}()"
    return f"{predicate}({', '.join(arg_strs)})"
