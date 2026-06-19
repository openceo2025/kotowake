"""JIR → 自然日本語テンプレート（M4 強化版）。

CLAUDE.md §2.7 段階1: 論理エンジン + テンプレートで JIR → 自然文を生成。

強化ポイント:
  - 多様な文型（平叙・否定・推定・条件・例外・質問）
  - 文末表現の豊富なバリエーション
  - 語順スクランブリング（ランダム）
  - 規則・例外の自然な日本語表現
  - 様相（可能・義務・禁止）の自然な組み込み
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..logic.atoms import Atom
from ..logic.truth_values import TruthValue

# 役割 → 格助詞の逆写像
_ROLE_TO_PARTICLE: dict[str, str] = {
    "主体": "が",
    "対象": "を",
    "相手": "に",
    "場所": "で",
    "手段": "で",
    "起点": "から",
    "共同": "と",
    "方向": "へ",
    "限度": "まで",
    "時点": "に",
    "原因": "で",
    "目的": "に",
}

# 文末表現のバリエーション（辞書形＝終止形の直後に接続）
_TRUTH_SUFFIXES: dict[TruthValue, list[str]] = {
    TruthValue.TRUE: [
        "。", "。", "。",
        "のだ。", "のである。",
    ],
    TruthValue.FALSE: [
        "わけではない。", "のではない。",
        "ことはない。", "とはいえない。",
    ],
    TruthValue.PRESUMED_TRUE: [
        "かもしれない。", "だろう。",
        "と思われる。", "に違いない。",
        "はずだ。", "ようだ。",
    ],
    TruthValue.PRESUMED_FALSE: [
        "わけではないだろう。", "ことはないだろう。",
        "のではないか。",
    ],
    TruthValue.UNKNOWN: [
        "とは限らない。",
        "かどうかは不明だ。", "とは断言できない。",
    ],
}

# 条件表現のバリエーション
_CONDITION_PREFIXES = [
    "もし{cond}ならば、{conc}。",
    "{cond}ならば、{conc}。",
    "{cond}場合は、{conc}。",
    "{cond}ときは、{conc}。",
]

_EXCEPTION_PREFIXES = [
    "ただし、{cond}場合は、{conc}。",
    "ただ、{cond}ときは、{conc}。",
    "例外として、{cond}ならば、{conc}。",
    "しかし、{cond}場合は、{conc}。",
]

# 質問表現のバリエーション（辞書形の直後に接続）
_QUESTION_SUFFIXES = [
    "か？", "だろうか？", "かどうか？", "のだろうか？",
]


def _conjugate_past(predicate: str) -> str:
    """述語基本形を過去形（タ形）に活用する。"""
    if not predicate:
        return predicate
    last = predicate[-1]
    if predicate.endswith("する"):
        return predicate[:-2] + "した"
    if predicate == "来る":
        return "来た"
    if predicate.endswith("る"):
        return predicate[:-1] + "た"
    if last == "す":
        return predicate[:-1] + "した"
    if last == "く":
        return predicate[:-1] + "いた"
    if last == "ぐ":
        return predicate[:-1] + "いだ"
    if last in ("ぶ", "む", "ぬ"):
        return predicate[:-1] + "んだ"
    if last in ("つ", "う"):
        return predicate[:-1] + "った"
    return predicate + "た"


def _conjugate_nonpast(predicate: str) -> str:
    """述語基本形を非過去形（ル形）で返す。"""
    return predicate


def atom_to_natural(atom: Atom, value: TruthValue = TruthValue.TRUE) -> str:
    """JIR アトムと真理値を自然日本語文に変換する。

    語順はランダムにスクランブルされる。
    真理値に応じて複数の文末表現からランダムに選ばれる。
    """
    args = list(atom.args)
    random.shuffle(args)

    chunks = []
    for role, val in args:
        particle = _ROLE_TO_PARTICLE.get(role, "に")
        chunks.append(f"{val}{particle}")

    # 述語は辞書形（終止形）のまま使う。活用は接尾辞が吸収する設計。
    if atom.modality:
        if atom.modality == "可能":
            chunks.append(f"{atom.predicate}できる")
        elif atom.modality == "義務":
            chunks.append(f"{atom.predicate}すべき")
        elif atom.modality == "禁止":
            chunks.append(f"{atom.predicate}してはいけない")
        else:
            chunks.append(atom.predicate)
    else:
        chunks.append(atom.predicate)

    sentence = "".join(chunks)

    # 文末表現（真理値に応じてランダム選択）
    suffixes = _TRUTH_SUFFIXES.get(value, ["。"])
    suffix = random.choice(suffixes)

    return sentence + suffix


def fact_to_natural(fact_id: str, atom: Atom, value: TruthValue) -> str:
    """事実を自然文に変換。"""
    return atom_to_natural(atom, value)


def rule_to_natural(
    conditions: list[Atom],
    conclusion: Atom,
    is_exception: bool = False,
) -> str:
    """規則を自然な条件文に変換。

    Args:
        conditions: 条件アトムのリスト
        conclusion: 結論アトム
        is_exception: 例外規則の場合 True

    Returns:
        自然日本語の条件文
    """
    cond_strs = []
    for cond in conditions:
        # 条件部は非過去の仮定形
        cond_nat = atom_to_condition_natural(cond)
        cond_strs.append(cond_nat)

    cond_part = "かつ".join(cond_strs)
    conc_nat = atom_to_natural(conclusion, TruthValue.TRUE).rstrip("。")

    if is_exception:
        tmpl = random.choice(_EXCEPTION_PREFIXES)
    else:
        tmpl = random.choice(_CONDITION_PREFIXES)

    return tmpl.format(cond=cond_part, conc=conc_nat)


def query_to_natural(atom: Atom) -> str:
    """質問アトムを自然な疑問文に変換。"""
    args = list(atom.args)
    random.shuffle(args)

    chunks = []
    for role, val in args:
        particle = _ROLE_TO_PARTICLE.get(role, "に")
        chunks.append(f"{val}{particle}")

    if atom.modality:
        if atom.modality == "可能":
            chunks.append(f"{atom.predicate}できる")
        elif atom.modality == "義務":
            chunks.append(f"{atom.predicate}すべき")
        elif atom.modality == "禁止":
            chunks.append(f"{atom.predicate}してはいけない")
    else:
        chunks.append(atom.predicate)

    sentence = "".join(chunks)
    suffix = random.choice(_QUESTION_SUFFIXES)
    return sentence + suffix


# 述語の非過去形（条件部用）
def atom_to_condition_natural(atom: Atom) -> str:
    """条件部用の自然文（非過去の基本形。テンプレート側で条件接続詞を付与）。"""
    args = list(atom.args)
    random.shuffle(args)

    chunks = []
    for role, val in args:
        particle = _ROLE_TO_PARTICLE.get(role, "に")
        chunks.append(f"{val}{particle}")

    # 非過去基本形（「する」「だ」のまま。条件形はテンプレートが付与）
    chunks.append(atom.predicate)
    return "".join(chunks)


@dataclass
class TemplateStats:
    count: int = 0
    patterns_used: set[str] = field(default_factory=set)


_template_stats = TemplateStats()


def get_stats() -> TemplateStats:
    return _template_stats
