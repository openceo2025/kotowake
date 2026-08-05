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

# 複合助詞（「に」+ 動詞の連用/テ形）→ 深層格。
#
# 「に」の多義として NN に渡してはならない。これらは**閉じた表**であり、
# CLAUDE.md §2.1 の判断基準「有限の規則表で書き切れるか」が真である。
# 書き切れるものを NN に移すのは規則層の敗北である。
#
# 実測では、この表が無いために「〜について」「〜に関して」が
# 既定の 相手 に落ち、訓練コーパス全体で 679 件の捏造された 相手 を
# 生んでいた（docs/reports/v2-compound-particles.md）。
#
# 後続語は UniDic の語彙素（normalized）で照合する。表層は
# 「ついて/つき/ついても」と揺れるが語彙素は「付く」で一つに定まる。
# 語彙素は UniDic が返すものをそのまま書く。「について」の「つい」は
# 漢字の「付く」ではなく**ひらがなの「つく」**に正規化される。
# 辞書が言う形を推測で書き換えないこと。
#
# 「因る」（〜による/により）はここに入れない。受身の動作主か手段かは
# 文の態で決まり、既に `converter._passive_role` が見ている。
# 二重に扱えば、そちらの正しい判定を上書きしてしまう。
COMPOUND_NI_TO_ROLE: dict[str, str] = {
    # 主題化。「安全管理表について確認した」の 安全管理表 は確認される物である
    "つく": "対象",  # 〜について
    "関する": "対象",
    "対する": "対象",
    "巡る": "対象",
    # 場所・場面
    "於く": "場所",  # 〜において
    # 根拠
    "基づく": "手段",
    "沿う": "手段",
    # 時点
    "際する": "時点",  # 〜に際して
    # 視点・方向
    "とる": "相手",  # 〜にとって
    "向ける": "方向",  # 〜に向けて
}

# 「に」の多義解消用ヒューリスティック（M2）:
# 値の字面・品詞から推定する。本格的な文脈解消は NN（M5+）に委ねる。
_TIME_SUFFIXES = frozenset({"年", "月", "日", "時", "分", "秒", "曜日", "年度", "学期"})
_TIME_WORDS = frozenset({"今日", "明日", "昨日", "来週", "先週", "今週", "今月", "来月", "先月"})
_LOCATION_SUFFIXES = frozenset({"市", "町", "村", "県", "国", "駅", "店", "所", "場", "室"})


# 人物に付く敬称。値の同一性からは外す。
#
# これは採点合わせではなく**論理の要請**である。「杉本さん」と「杉本」が
# 別のアトムになれば、一方についての事実と他方についての質問が
# エンジンの中で結びつかない。同じ個体は同じ名前でなければならない。
#
# CLAUDE.md §2.5「裸のトークンはアトムの同一性に含める」の裏返しで、
# 敬称は同一性に**含めない**。
#
# ただし表層の後方一致で剥がしてはならない。「お客様」の「様」は
# 語の一部であり、剥がすと「お客」という別語になる。
# 直前が固有名詞であることを形態論で確かめてから剥がす
# （`converter._strip_trailing_honorific`）。
HONORIFIC_SUFFIXES: tuple[str, ...] = (
    "さん",
    "ちゃん",
    "様",
    "さま",
    "氏",
    "君",
    "くん",
    "殿",
    "どの",
)


def is_honorific(surface: str) -> bool:
    return surface in HONORIFIC_SUFFIXES


def is_case_particle(pos: str, pos_detail: str) -> bool:
    """この (pos, pos_detail) が格助詞かどうかを返す。

    「で」は ではない の一部として現れることもあるが、
    引数抽出は述語より前のトークンだけを見るため、その文脈では出現しない。
    """
    return pos == "助詞" and pos_detail == "格助詞"


def is_topic_or_focus(surface: str) -> bool:
    return surface in _TOPIC_AND_FOCUS_PARTICLES


def compound_ni_role(follower_lemma: str) -> str | None:
    """「に」の直後の語彙素から、複合助詞としての役割を引く。

    該当しなければ None を返し、呼び出し側は通常の「に」として扱う。
    """
    return COMPOUND_NI_TO_ROLE.get(follower_lemma)


def particle_to_role(
    particle: str,
    value: str | None = None,
    pos_detail: str = "",
    follower_lemma: str = "",
) -> str:
    """助詞を深層格役割に写像する。

    Args:
        particle: 助詞の表層形（が/を/に/で/から/と/へ/まで）
        value: 助詞の直前にあった名詞句の表層形（「に」の多義解消に使う）
        pos_detail: value の UniDic 品詞中分類（固有名詞-人名 等）
        follower_lemma: 「に」の直後の語彙素。複合助詞の判定に使う

    Returns:
        役割名。未知の助詞の場合は ParticleMappingError。
    """
    if particle in _TOPIC_AND_FOCUS_PARTICLES:
        raise ParticleMappingError(
            f"とりたて助詞 {particle!r} は役割に写像できません（M3+ で量化として扱います）"
        )

    if particle == "に":
        # 複合助詞が先。「〜について」の「に」を単独の「に」として
        # 読むと、既定の 相手 に落ちてしまう。
        compound = compound_ni_role(follower_lemma) if follower_lemma else None
        if compound is not None:
            return compound
        if value is not None:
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
    # デフォルト。
    #
    # train の「に」スロットは 対象 59% / 主体 38% / 相手 2% であり、既定の 相手 は
    # 最も少ない読みである。だが**ここを 対象 にしてはならない。**
    # 「太郎が花子に本を渡した」の 花子 は相手であり、AGENTS.md §17 Case 1 が
    # それを正としている。実際に既定を変えると 23 件のテストが落ちた。
    #
    # 分布が言っているのは「に格が対象になる形が多い」ことであって、
    # 「に格は対象である」ことではない。対象が空いているときだけ効く話なので、
    # 既定ではなく後段の裁定（nlp/ni_arbitration.py）で扱う。
    return "相手"


class ParticleMappingError(Exception):
    pass
