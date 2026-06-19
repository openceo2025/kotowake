"""規則ベース自然日本語 → JIR 変換パイプライン。

M2 の主エントリポイント: natural_to_jir()。
パイプライン:
  自然文 → 文分割 → 各文:
    1. 形態素解析 (tokenizer)
    2. 分裂文検出・正規化 (〜のは〜だ → 正準語順)
    3. 文末接尾パターン除去 (split_suffix)
    4. コア領域から述語特定 + 引数抽出 (助詞→役割写像)
    5. 接尾領域から演算子パターンマッチ → 真理値決定
    6. JIR リテラル生成
  → JIR テキスト

M2 で扱える文型:
  - 単純平叙文（〜が〜を〜する。）
  - 否定文（〜わけではない。）
  - 不確実文（〜とは限らない。）
  - 分裂文（〜のは〜だ。）
  - 推定文（〜かもしれない。）

M2 で扱えない（明示的にエラーまたはスキップ）:
  - 条件文（〜ば、〜たら、〜なら）
  - 複文（て形接続、から、ので、ただし）
  - 量化（だけ、しか、も）
  - 省略補完
"""

from __future__ import annotations

import re
from dataclasses import dataclass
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
_PREDICATE_POS = frozenset({"動詞", "形容詞"})
_ARG_VALUE_POS = frozenset({"名詞", "代名詞", "数詞", "接頭辞", "接尾辞"})
_ARGUMENT_PARTICLE_SURFACES = frozenset({"まで"})


class NlpConversionError(Exception):
    """自然文→JIR 変換が構造的に不可能な場合。"""
    pass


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
        start_id: 最初の事実ID番号（F1 から始まる）。

    Returns:
        JIR テキスト。空入力の場合は空文字列。
    """
    text = text.strip()
    if not text:
        return ""

    sentences = _split_sentences(text)
    if not sentences:
        sentences = [text]

    lines: list[str] = []
    fact_id = start_id

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        tokens = tokenize(sentence)
        if not tokens:
            continue

        # 分裂文の前処理（正準語順への正規化）
        tokens = _normalize_cleft_if_needed(tokens)

        # 文末接尾パターンを除去 → コア領域と接尾領域に分割
        core_tokens, suffix_tokens = split_suffix(tokens)

        # 述語を特定（コア領域の右端から探す）
        pred_index = _find_predicate_index(core_tokens)
        if pred_index is None:
            raise NlpConversionError(
                f"述語が見つかりません: {sentence!r}"
            )

        predicate = _predicate_from_tokens(core_tokens, pred_index)

        # 引数抽出（コア領域の述語より前のトークンから）
        args = _extract_arguments(core_tokens, pred_index)

        # 演算子解析（接尾領域から）
        operator = parse_operators(suffix_tokens)

        # 未知パターン警告
        warning = warn_unknown_suffix(suffix_tokens)
        if warning:
            lines.append(warning)

        # JIR リテラル生成
        atom_str = _build_literal(predicate, args, operator.modality)
        if operator.truth_result is TruthValue.TRUE:
            lines.append(f"事実 F{fact_id}: {atom_str}")
        else:
            lines.append(f"事実 F{fact_id}: {atom_str} = {operator.truth_result}")

        fact_id += 1

    return "\n".join(lines)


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
    """コア領域から述語（動詞または形容詞）の位置を右から探す。

    接尾はすでに除去されているため、右端にある動詞・形容詞が述語。
    """
    for i in range(len(tokens) - 1, -1, -1):
        if tokens[i].pos in _PREDICATE_POS:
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
    """述語より前のトークン列から、格助詞でマークされた引数を抽出する。

    アルゴリズム: トークンを左から走査。
    格助詞が見つかったら、その直前のトークン（名詞）を値として取得し、
    助詞を役割に写像する。とりたて助詞（は/も 等）はスキップ。
    """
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
    """格助詞の直前にあり、値として適格なトークンを探す。

    とりたて助詞（は/も 等）が挟まっている場合はそれを飛ばしてさらに前を探す。
    """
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
    """分裂文（〜のは〜だ）の検出。

    パターン: 動詞+た + の(準体助詞) + は(係助詞) + 名詞 + だ(助動詞)
    """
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
    """分裂文を正準語順に正規化する。

    本を花子に渡したのは太郎だ。
    → 太郎 + が + 本 + を + 花子 + に + 渡し + た
    """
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
