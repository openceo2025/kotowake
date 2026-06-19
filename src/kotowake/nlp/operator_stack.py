"""文末演算子スタック抽出。

CLAUDE.md §2.2: 日本語の文末述語複合体は規則的に積層する。
語幹 + (使役) + (受身・可能) + (否定) + (時制・相) + (モダリティ)。
右から左に pop すれば演算子列が取れる。後置記法の式とみなせる。

M2 では述語より後ろのトークン列（接尾領域）を抽出し、
既知のパターン（lemma のタプル）と最長一致でマッチして真理値変換を決める。
未知のパターンは 真 にフォールバックし、警告コメントを残す。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..logic.truth_values import TruthValue
from .tokenizer import Token


@dataclass(frozen=True)
class Operator:
    """文末から抽出された演算子。"""

    name: str  # 日本語名（過去/否定/不確実 等）
    truth_result: TruthValue  # この演算子が導く真理値


# 文末パターン定義。
# 各パターンは (正規形のタプル, 演算子名, 真理値) の3つ組。
# タプルは右端（文末側）からの順序。マッチは最長一致。
# 「た」は UniDic では た(lemma=た)、「ない」は文脈により 無い/ない の2通り。
_PATTERNS: list[tuple[tuple[str, ...], str, TruthValue]] = [
    # 否定: 〜たわけではない / 〜るわけではない
    (("た", "訳", "で", "は", "無い"), "否定（わけではない）", TruthValue.FALSE),
    (("た", "訳", "で", "は", "ない"), "否定（わけではない）", TruthValue.FALSE),
    # 不確実: 〜たとは限らない / 〜るとは限らない
    (("た", "と", "は", "限る", "ない"), "不確実（とは限らない）", TruthValue.UNKNOWN),
    # かもしれない（推定真） — UniDic では か(副助詞)+も(係助詞)+知れる(動詞)+ない(助動詞)
    (("た", "か", "も", "知れる", "ない"), "推定（かもしれない）", TruthValue.PRESUMED_TRUE),
    (("る", "か", "も", "知れる", "ない"), "推定（かもしれない）", TruthValue.PRESUMED_TRUE),
    # に違いない（推定真: 強） — に(格助詞)+違い(名詞)+無い(形容詞)
    (("た", "に", "違い", "無い"), "推定（に違いない）", TruthValue.PRESUMED_TRUE),
    (("る", "に", "違い", "無い"), "推定（に違いない）", TruthValue.PRESUMED_TRUE),
    # 過去（デフォルト: 真）
    (("た",), "過去", TruthValue.TRUE),
    # 非過去
    (("る",), "非過去", TruthValue.TRUE),
    # 断定（コピュラ）
    (("だ",), "断定", TruthValue.TRUE),
    # デス・マス体
    (("た", "です"), "丁寧過去", TruthValue.TRUE),
    (("た", "ます"), "丁寧過去", TruthValue.TRUE),
    (("る", "です"), "丁寧非過去", TruthValue.TRUE),
    (("る", "ます"), "丁寧非過去", TruthValue.TRUE),
]


class OperatorParseError(Exception):
    """文末パターンが一つもマッチしなかった場合。"""
    pass


def split_suffix(tokens: list[Token]) -> tuple[list[Token], list[Token]]:
    """トークン列を (コア, 文末接尾) に分割する。

    文末の補助記号（句点等）を除去した後、右端から既知の接尾パターンと
    最長一致させ、マッチしたトークン群を接尾領域として切り離す。

    これにより、接尾に含まれる動詞・形容詞（例: 「ない」「限る」）が
    述語として誤検出されるのを防ぐ。

    Returns:
        (core_tokens, suffix_tokens)
        suffix_tokens は補助記号を除外済み。
        どのパターンにもマッチしない場合は (tokens, []) を返す。
    """
    # 補助記号を除いたトークン列を用意
    content_tokens = [t for t in tokens if t.pos != "補助記号"]
    if not content_tokens:
        return list(tokens), []

    lemmas = tuple(t.normalized for t in content_tokens)

    # 最長一致でパターンを探す
    for pattern_lemmas, _name, _truth in _PATTERNS:
        if len(pattern_lemmas) > len(lemmas):
            continue
        if lemmas[-len(pattern_lemmas) :] == pattern_lemmas:
            suffix_len = len(pattern_lemmas)
            core = content_tokens[:-suffix_len]
            suffix = content_tokens[-suffix_len:]
            return core, suffix

    # どのパターンにもマッチしない
    return content_tokens, []


def parse_operators(suffix_tokens: list[Token]) -> Operator:
    """文末接尾領域から演算子を抽出する。

    右端の正規形タプルから最長一致でパターンを探す。
    複数のパターンが積層している場合は、最も右（最も外側）のパターンが勝つ
    （M2 では単一パターンのみサポート。M3+ でスタック化）。

    Returns:
        マッチした Operator。どのパターンにもマッチしない場合は
        デフォルトの Operator(name="断定", truth_result=真) を返す。
    """
    if not suffix_tokens:
        return Operator("断定", TruthValue.TRUE)

    lemmas = tuple(t.normalized for t in suffix_tokens)

    for pattern_lemmas, name, truth in _PATTERNS:
        if len(pattern_lemmas) > len(lemmas):
            continue
        if lemmas[-len(pattern_lemmas) :] == pattern_lemmas:
            return Operator(name, truth)

    return Operator("断定（未知の文末パターン）", TruthValue.TRUE)


def warn_unknown_suffix(suffix_tokens: list[Token]) -> str | None:
    """未知の文末パターンがある場合、JIR コメントとして警告を返す。"""
    if not suffix_tokens:
        return None

    lemmas = tuple(t.normalized for t in suffix_tokens)

    for pattern_lemmas, _name, _truth in _PATTERNS:
        if len(pattern_lemmas) > len(lemmas):
            continue
        if lemmas[-len(pattern_lemmas) :] == pattern_lemmas:
            return None

    surfaces = "".join(t.surface for t in suffix_tokens)
    return f"# 警告: 文末パターン「{surfaces}」は未知です。真として扱います。"
