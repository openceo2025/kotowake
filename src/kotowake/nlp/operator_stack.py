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
    modality: str | None = None  # 義務/禁止など、アトムに載せる様相


# 文末パターン定義。
# 各パターンは (正規形のタプル, 演算子名, 真理値) の3つ組。
# タプルは右端（文末側）からの順序。マッチは最長一致。
# 「た」は UniDic では た(lemma=た)、「ない」は文脈により 無い/ない の2通り。
_PATTERNS: list[tuple[tuple[str, ...], str, TruthValue, str | None]] = [
    # 義務・禁止: 真理値ではなくアトム様相へ載せる
    (("べし", "だ"), "義務（べきだ）", TruthValue.TRUE, "義務"),
    (("べし",), "義務（べき）", TruthValue.TRUE, "義務"),  # べき単独（質問文等）
    (("て", "は", "行く", "ない"), "禁止（してはいけない）", TruthValue.TRUE, "禁止"),
    # 否定: 〜たわけではない / 〜るわけではない
    (("た", "訳", "で", "は", "無い"), "否定（わけではない）", TruthValue.FALSE, None),
    (("た", "訳", "で", "は", "ない"), "否定（わけではない）", TruthValue.FALSE, None),
    (("事", "は", "無い"), "否定（ことはない）", TruthValue.FALSE, None),
    # 不確実: 〜たとは限らない / 〜るとは限らない
    (("た", "と", "は", "限る", "ない"), "不確実（とは限らない）", TruthValue.UNKNOWN, None),
    (("と", "は", "断言", "出来る", "ない"), "不確実（とは断言できない）", TruthValue.UNKNOWN, None),
    # かもしれない（推定真）
    # 「かも知れない」部は表面・lemma とも一定なので動詞の活用形に依存しない
    (("た", "か", "も", "知れる", "ない"), "推定（かもしれない）", TruthValue.PRESUMED_TRUE, None),
    (("か", "も", "知れる", "ない"), "推定（かもしれない）", TruthValue.PRESUMED_TRUE, None),
    # に違いない（推定真: 強）
    (("た", "に", "違い", "無い"), "推定（に違いない）", TruthValue.PRESUMED_TRUE, None),
    (("る", "に", "違い", "無い"), "推定（に違いない）", TruthValue.PRESUMED_TRUE, None),
    (("に", "違い", "無い"), "推定（に違いない）", TruthValue.PRESUMED_TRUE, None),
    (("筈", "だ"), "推定（はずだ）", TruthValue.PRESUMED_TRUE, None),
    (("と", "は", "考える", "難い"), "推定偽（とは考えにくい）", TruthValue.PRESUMED_FALSE, None),
    # 可能・できる
    (("事", "が", "出来る"), "可能（ことができる）", TruthValue.TRUE, "可能"),
    # 否定（進行形）: 〜ていない（する/為る はコアに残す）
    # 「い」は UniDic で lemma=居る に正規化されるため「居る」でも定義
    (("て", "居る", "ない"), "否定（ていない）", TruthValue.FALSE, None),
    (("て", "いる", "ない"), "否定（ていない）", TruthValue.FALSE, None),
    (("て", "い", "ない"), "否定（ていない）", TruthValue.FALSE, None),
    # 否定（過去）: 〜なかった。「ない」+「た」で、単独の「ない」より長い。
    # これが無いと「受領しなかった」の否定が接尾領域に入らず、
    # 「た」だけが残って 過去=真 と読まれる（否定の消失）。
    (("ない", "た"), "否定（なかった）", TruthValue.FALSE, None),
    (("無い", "た"), "否定（なかった）", TruthValue.FALSE, None),
    (("て", "居る", "ない", "た"), "否定（ていなかった）", TruthValue.FALSE, None),
    # 否定（丁寧）: 〜ません / 〜ませんでした。「ん」は lemma=ず。
    (("ます", "ず"), "否定（ません）", TruthValue.FALSE, None),
    # 「ませんでした」の「でし」は lemma=です（だ ではない）
    (("ます", "ず", "です", "た"), "否定（ませんでした）", TruthValue.FALSE, None),
    (("て", "居る", "ます", "ず"), "否定（ておりません）", TruthValue.FALSE, None),
    (("て", "居る", "ます", "ず", "です", "た"), "否定（ておりませんでした）", TruthValue.FALSE, None),
    # 否定（文語・連用）: 〜ず
    (("ず",), "否定（ず）", TruthValue.FALSE, None),
    # 否定（単純・形容詞）: 〜ない（最長一致で上に長いパターンがあると勝たない）
    (("ない",), "否定（ない）", TruthValue.FALSE, None),
    (("無い",), "否定（ない）", TruthValue.FALSE, None),
    # 不確実（とは限らない・非過去形）: 承認するとは限らない 等
    (("と", "は", "限る", "ない"), "不確実（とは限らない）", TruthValue.UNKNOWN, None),
    # 過去（デフォルト: 真）
    (("た",), "過去", TruthValue.TRUE, None),
    # 非過去
    (("る",), "非過去", TruthValue.TRUE, None),
    # 断定（コピュラ）
    (("だ",), "断定", TruthValue.TRUE, None),
    # ── 敬体の文末演算子 ──────────────────────────────────────────
    # 平体だけを持っていたため、「かもしれません」が 推定真 ではなく
    # 偽 に落ちていた（推定を否定に潰す = CLAUDE.md §4 の最重度のバグ）。
    # 敬体では否定辞が「ない」ではなく「ます」+「ず」になり、
    # 「〜に違いない」の 無い が「〜に違いありません」では 有る に替わる。
    # 意味は平体と同じなので、真理値・様相も同じものを割り当てる。
    (("た", "訳", "で", "は", "有る", "ます", "ず"),
     "否定（わけではありません）", TruthValue.FALSE, None),
    (("訳", "で", "は", "有る", "ます", "ず"),
     "否定（わけではありません）", TruthValue.FALSE, None),
    (("事", "は", "有る", "ます", "ず"),
     "否定（ことはありません）", TruthValue.FALSE, None),
    (("た", "と", "は", "限る", "ます", "ず"),
     "不確実（とは限りません）", TruthValue.UNKNOWN, None),
    (("と", "は", "限る", "ます", "ず"),
     "不確実（とは限りません）", TruthValue.UNKNOWN, None),
    (("た", "か", "も", "知れる", "ます", "ず"),
     "推定（かもしれません）", TruthValue.PRESUMED_TRUE, None),
    (("か", "も", "知れる", "ます", "ず"),
     "推定（かもしれません）", TruthValue.PRESUMED_TRUE, None),
    (("た", "に", "違い", "有る", "ます", "ず"),
     "推定（に違いありません）", TruthValue.PRESUMED_TRUE, None),
    (("に", "違い", "有る", "ます", "ず"),
     "推定（に違いありません）", TruthValue.PRESUMED_TRUE, None),
    (("筈", "です"), "推定（はずです）", TruthValue.PRESUMED_TRUE, None),
    (("事", "が", "出来る", "ます"), "可能（ことができます）", TruthValue.TRUE, "可能"),
    (("べし", "です"), "義務（べきです）", TruthValue.TRUE, "義務"),
    # 義務（なければならない）。平体も入っていなかった。
    # 「なけれ」+「ば」が条件節に見えるため、規則として誤読されていた。
    (("ない", "ば", "成る", "ない"),
     "義務（なければならない）", TruthValue.TRUE, "義務"),
    (("ない", "ば", "成る", "ます", "ず"),
     "義務（なければなりません）", TruthValue.TRUE, "義務"),
    (("て", "は", "行く", "ます", "ず"),
     "禁止（してはいけません）", TruthValue.TRUE, "禁止"),
    (("ない", "て", "下さる"), "禁止（ないでください）", TruthValue.TRUE, "禁止"),
    # デス・マス体
    (("た", "です"), "丁寧過去", TruthValue.TRUE, None),
    (("た", "ます"), "丁寧過去", TruthValue.TRUE, None),
    (("る", "です"), "丁寧非過去", TruthValue.TRUE, None),
    (("る", "ます"), "丁寧非過去", TruthValue.TRUE, None),
]

# 最長一致を保証するため、パターン長の降順にソートしたリスト。
# split_suffix / parse_operators / warn_unknown_suffix はこちらを参照する。
_PATTERNS_BY_LENGTH = sorted(_PATTERNS, key=lambda p: len(p[0]), reverse=True)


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
    # 補助記号を除いたトークン列を用意。
    # 読点だけは残す。コア側で名詞句の切れ目として要る（「鍵、管理人に返した」）。
    # lemma 列の突き合わせには読点が入らないよう、末尾の記号は先に落としてある。
    content_tokens = [
        t for t in tokens if t.pos != "補助記号" or t.surface == "、"
    ]
    if not content_tokens:
        return list(tokens), []

    lemmas = tuple(t.normalized for t in content_tokens)

    # 最長一致でパターンを探す（長い順にソート済み）
    for pattern_lemmas, _name, _truth, _modality in _PATTERNS_BY_LENGTH:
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

    # 表面形による推定の上書き（lemma に潰れる「だろう→だ」「でしょう→です」を救出）
    surfaces = tuple(t.surface for t in suffix_tokens)
    if any(s in ("だろう", "でしょう") for s in surfaces):
        return Operator("推定（だろう）", TruthValue.PRESUMED_TRUE)

    for pattern_lemmas, name, truth, modality in _PATTERNS_BY_LENGTH:
        if len(pattern_lemmas) > len(lemmas):
            continue
        if lemmas[-len(pattern_lemmas) :] == pattern_lemmas:
            return Operator(name, truth, modality)

    return Operator("断定（未知の文末パターン）", TruthValue.TRUE)


def warn_unknown_suffix(suffix_tokens: list[Token]) -> str | None:
    """未知の文末パターンがある場合、JIR コメントとして警告を返す。"""
    if not suffix_tokens:
        return None

    lemmas = tuple(t.normalized for t in suffix_tokens)

    for pattern_lemmas, _name, _truth, _modality in _PATTERNS_BY_LENGTH:
        if len(pattern_lemmas) > len(lemmas):
            continue
        if lemmas[-len(pattern_lemmas) :] == pattern_lemmas:
            return None

    surfaces = "".join(t.surface for t in suffix_tokens)
    return f"# 警告: 文末パターン「{surfaces}」は未知です。真として扱います。"
