"""データ増殖（M4: スクランブリング・文末モダリティ差し替え・助詞マスク）。

CLAUDE.md §2.2: 語順の自由（スクランブリング）→ 同一JIRに正規化される語順違い文は
健全なデータ拡張。学習データを規則で何倍にも増やせる。

CLAUDE.md §2.7: スクランブリング・文末モダリティ差し替え・助詞マスクで規則的に増殖。
"""

from __future__ import annotations

import random
from itertools import permutations

from ..logic.truth_values import TruthValue

# 文末モダリティのバリエーション（意味を変えずに言い換え可能なものだけ）
_MODALITY_VARIANTS: dict[str, list[str]] = {
    # 真 → 様々な断定表現
    "。": ["。", "のだ。", "のである。", "です。", "だ。", "である。"],
    # 偽 → 様々な否定表現
    "わけではない。": [
        "わけではない。",
        "のではない。",
        "ことはない。",
        "とはいえない。",
    ],
    # 推定真 → 様々な推量表現
    "かもしれない。": [
        "かもしれない。",
        "だろう。",
        "と思われる。",
        "に違いない。",
        "のはずだ。",
    ],
    # 不確実 → 様々な非断定表現
    "とは限らない。": [
        "とは限らない。",
        "とは断言できない。",
        "かどうかは不明だ。",
        "かはわからない。",
    ],
}


def scramble_word_order(text: str) -> list[str]:
    """文中の助詞句の語順を入れ替えたバリエーションを生成する。

    日本語は語順が自由で、助詞が役割を保つため、同一JIRに正規化される。
    単文（主語+目的語+述語）の引数部分を並べ替える。

    Returns:
        異なる語順の文のリスト（元の文を含む）。最大6通り。
    """
    # 簡易実装: 「Xが」「Yを」「Zに」といった助詞句を抽出し、並べ替える
    import re

    # 名詞+助詞 のパターンを抽出
    chunks = re.findall(r'[^。！？]+?[がをにでからとへまで]', text)
    if len(chunks) <= 1:
        return [text]

    # 述語部分（最後の動詞以降）
    rest_match = re.search(r'([^がをにでからとへまで]+[たるいす]。?)$', text)
    rest = rest_match.group(1) if rest_match else ""

    variants = []
    seen = set()
    for perm in permutations(chunks):
        variant = "".join(perm) + rest
        if variant not in seen:
            seen.add(variant)
            variants.append(variant)
        if len(variants) >= 6:
            break

    return variants if variants else [text]


def vary_sentence_final(text: str) -> list[str]:
    """文末モダリティを同義の別表現に差し替えたバリエーションを生成する。"""
    variants = []
    for suffix, alts in _MODALITY_VARIANTS.items():
        if text.endswith(suffix):
            base = text[: -len(suffix)]
            for alt in alts:
                variants.append(base + alt)
            break
    return variants if variants else [text]


def mask_particle(text: str) -> list[str]:
    """文中の助詞を1つ「＊」にマスクした訓練例を生成する。

    タスク3（助詞マスク復元）用。
    マスクする助詞: が、を、に、で、から、と、へ、まで
    """
    particles = ["が", "を", "に", "で", "から", "と", "へ", "まで"]
    variants = []
    for p in particles:
        if p in text:
            # 最初の出現だけマスク
            masked = text.replace(p, "＊", 1)
            if masked != text:
                variants.append(masked)
    return variants


def augment_single(text: str, jir: str) -> list[tuple[str, str]]:
    """1つの（自然文, JIR）ペアからデータ拡張で複数ペアを生成する。

    増殖戦略:
      1. 語順スクランブリング → 最大6通り
      2. 文末モダリティ差し替え → 各1-5通り
      3. 助詞マスク（タスク3用）→ 各1-8通り

    スクランブリングとモダリティ差し替えの積で増やす。
    助詞マスクは別タスク用に独立して追加。

    Returns:
        (自然文, JIR) のペアのリスト
    """
    pairs: list[tuple[str, str]] = [(text, jir)]

    # 語順スクランブリング
    scrambled = scramble_word_order(text)
    for s in scrambled[1:]:  # 元の文以外
        pairs.append((s, jir))

    # 文末モダリティ差し替え
    for base_text, base_jir in list(pairs):
        varied = vary_sentence_final(base_text)
        for v in varied[1:]:
            pairs.append((v, base_jir))

    # 助詞マスク
    for base_text, base_jir in list(pairs):
        masked = mask_particle(base_text)
        for m in masked:
            pairs.append((m, base_jir + "  # 助詞マスク訓練用"))

    return pairs
