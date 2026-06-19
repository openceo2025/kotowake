"""助詞→深層格役割の写像表。

CLAUDE.md §2.2: 格助詞（が/を/に/で/から/と/へ/まで）→
ラベル付き引数（深層格: 主体/対象/相手/場所/手段/起点/共同/方向/限度）。
写像表は規則で書ける。「に」の多義（相手/場所/時点/目的）のみヒューリスティック補助。
"""

from __future__ import annotations

from dataclasses import dataclass

# 格助詞 → 深層格（デフォルト）
PARTICLE_TO_ROLE: dict[str, str] = {
    "が": "主体",
    "を": "対象",
    "に": "相手",  # デフォルト。classify_ni が文脈に応じて上書き
    "で": "場所",
    "から": "起点",
    "と": "共同",
    "へ": "方向",
    "まで": "限度",
}

# 係助詞・とりたて助詞は役割に写像しない。
# 「は」はトピック設定（M3+ で量化・デフォルト規則に使う）。
# 「も」「だけ」「しか」「さえ」「こそ」は M3 で量化演算子として扱う。
_TOPIC_AND_FOCUS_PARTICLES = frozenset({"は", "も", "だけ", "しか", "さえ", "こそ", "のみ"})

# 「に」の多義解消用ヒューリスティック（M2）:
# 値の字面・品詞から推定する。本格的な文脈解消は NN（M5+）に委ねる。
_TIME_SUFFIXES = frozenset({"年", "月", "日", "時", "分", "秒", "曜日", "年度", "学期"})
_TIME_WORDS = frozenset({"今日", "明日", "昨日", "来週", "先週", "今週", "今月", "来月", "先月"})
_LOCATION_SUFFIXES = frozenset({"市", "町", "村", "県", "国", "駅", "店", "所", "場", "室"})


def is_case_particle(pos: str, pos_detail: str) -> bool:
    """この (pos, pos_detail) が格助詞かどうかを返す。

    「で」は ではない の一部として現れることもあるが、
    引数抽出は述語より前のトークンだけを見るため、その文脈では出現しない。
    """
    return pos == "助詞" and pos_detail == "格助詞"


def is_topic_or_focus(surface: str) -> bool:
    return surface in _TOPIC_AND_FOCUS_PARTICLES


def particle_to_role(particle: str, value: str | None = None, pos_detail: str = "") -> str:
    """助詞を深層格役割に写像する。

    Args:
        particle: 助詞の表層形（が/を/に/で/から/と/へ/まで）
        value: 助詞の直前にあった名詞句の表層形（「に」の多義解消に使う）
        pos_detail: value の UniDic 品詞中分類（固有名詞-人名 等）

    Returns:
        役割名。未知の助詞の場合は ParticleMappingError。
    """
    if particle in _TOPIC_AND_FOCUS_PARTICLES:
        raise ParticleMappingError(
            f"とりたて助詞 {particle!r} は役割に写像できません（M3+ で量化として扱います）"
        )

    if particle == "に" and value is not None:
        return _classify_ni(value, pos_detail)

    if particle not in PARTICLE_TO_ROLE:
        raise ParticleMappingError(
            f"未知の助詞です: {particle!r}（写像表: が/を/に/で/から/と/へ/まで のいずれか）"
        )

    return PARTICLE_TO_ROLE[particle]


def _classify_ni(value: str, pos_detail: str) -> str:
    """「に」の多義を値の字面からヒューリスティックに解消する。"""
    # 時間表現
    if value in _TIME_WORDS:
        return "時点"
    for suffix in _TIME_SUFFIXES:
        if value.endswith(suffix):
            return "時点"
    # 場所表現
    for suffix in _LOCATION_SUFFIXES:
        if value.endswith(suffix):
            return "場所"
    # 人名パターン
    if pos_detail in ("固有名詞",) and "人名" in pos_detail:
        return "相手"
    # デフォルト
    return "相手"


class ParticleMappingError(Exception):
    pass
