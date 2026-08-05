"""出来事述語の「が」項が動作主かどうかを決める（注釈契約 R6）。

## 何を決めるのか

`主体` は動作主である（CLAUDE.md §2.2、契約 R6）。
出来事述語において、出来事を引き起こしていない項は主格に立っていても `主体` ではない。

```text
緊急警報が作動した   警報は作動を引き起こしていない  -> 作動(対象=緊急警報)
委員長が到着した     委員長は自ら移動している        -> 到着(主体=委員長)
```

## どう見分けるか — 主語の有生性

無生物は出来事を引き起こさない。有生性は**閉じた形態の表**で判定する。

```text
人を表す接尾辞    者 員 士 官 師 長 家 手 人 主 客 生 民 方 夫 婦 係 役
組織を表す接尾辞  部 課 局 社 店 会 団 署 庁 院 所 室 班 隊 組 府 県 市 町 村 校 省
固有名詞（人名）  辞書が持っている。語のリストを手で書かない
```

CLAUDE.md §2.1 の基準「有限の規則表で書き切れるか」に照らして、
ここは書き切れる側である。実測（`docs/reports/v2-role-repair.md`）:

```text
train_v5     18/18   dev_v4  20/20   calibration  136/136
```

接尾辞だけでは train の人名（岡本・石川）を外した。辞書の固有名詞判定を足して
一致した。**語のリストではなく、辞書が持っている情報を使う。**

## 当てない場合

```text
同じアトムに 対象 がある   その 主体 は動作主である（他動詞）
状態述語                   R6 の範囲外（出来事ではない）
「が」に付いていない値      根拠が無い
```

この規則は経験則であり、規則層の層に属する。**gold をこれで書き換えてはならない**
（契約 §R6「gold を経験則で書き換えない」）。
"""

from __future__ import annotations

import re
import unicodedata

from .tokenizer import tokenize

# 人・組織を表す接尾辞。語彙ではなく形態の表である。
_PERSON_SUFFIX: tuple[str, ...] = (
    "者", "員", "士", "官", "師", "長", "家", "手", "人", "主", "客", "生", "民",
    "方", "夫", "婦", "係", "役",
)
_ORG_SUFFIX: tuple[str, ...] = (
    "部", "課", "局", "社", "店", "会", "団", "署", "庁", "院", "所", "室",
    "班", "隊", "組", "府", "県", "市", "町", "村", "校", "省",
)

_ATOM = re.compile(r"(?P<pred>[^\s(){}=,]+)\((?P<args>[^()]*)\)")
_VERBAL_TAILS: tuple[str, ...] = ("する", "し", "さ", "せ", "でき", "され")


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text))


def is_animate(value: str) -> bool:
    """人・組織を指す語か。指すなら出来事を引き起こしうる。

    判定は**形態素ごと**に行う。語末だけを見ると「監査員乙川夏」のように
    役割名の後ろに名前が付いた語を無生物と誤る。実際それで、が格の監査員が
    対象へ移されて 4 件壊れた。

    **誤検出は安全な向きである。** 有生と誤れば役割を動かさないだけで、
    無生と誤れば動作主を主題へ移してしまう。だから広めに有生と判定する。
    """
    value = _normalize(value)
    if not value:
        return False
    try:
        tokens = tokenize(value)
    except Exception:  # noqa: BLE001 - 解析できないなら動かさない
        return True

    # 接尾辞は複合名詞の意味的な主要部である。**主要部が先に効く。**
    #
    #   監査員乙川夏   接尾辞 員 -> 人   （後ろの 乙川夏 は名前）
    #   工程警告灯天卯 接尾辞 灯 -> もの （後ろの 天卯 は識別子）
    #
    # 主要部を見ずに固有名詞判定を先に当てると、辞書が 天 や 卯 を人名と
    # 読むために、警告灯が人になる。実際それで 4 件を取り逃した。
    suffixes = [t.surface for t in tokens if t.pos == "接尾辞"]
    if suffixes:
        return any(
            s.endswith(_PERSON_SUFFIX) or s.endswith(_ORG_SUFFIX) for s in suffixes
        )

    if any(
        token.pos_detail == "固有名詞" and token.pos_sub_detail in ("人名", "姓", "名")
        for token in tokens
    ):
        return True
    return value.endswith(_PERSON_SUFFIX) or value.endswith(_ORG_SUFFIX)


def _particle_after(sentence: str, value: str) -> str:
    text = _normalize(sentence)
    target = _normalize(value)
    if not target:
        return ""
    index = text.find(target)
    while index >= 0:
        tail = text[index + len(target) :]
        for particle in ("から", "まで", "が", "を", "に", "へ", "で", "と"):
            if tail.startswith(particle):
                return particle
        index = text.find(target, index + 1)
    return ""


def _is_stative(sentence: str, predicate: str) -> bool:
    """入力の中でその述語語が動詞として使われていないか。"""
    text = _normalize(sentence)
    target = _normalize(predicate)
    if not target or target not in text:
        return False
    index = text.find(target)
    while index >= 0:
        if text[index + len(target) :].startswith(_VERBAL_TAILS):
            return False
        index = text.find(target, index + 1)
    return True


def apply_agentivity(sentence: str, jir: str) -> str:
    """出来事述語の非動作主な「が」項を `主体` から `対象` へ移す。"""

    def rewrite(match: re.Match[str]) -> str:
        args: list[tuple[str, str]] = []
        for part in match.group("args").split(","):
            part = part.strip()
            if not part:
                continue
            if "=" in part:
                role, value = part.split("=", 1)
                args.append((role.strip(), value.strip()))
            else:
                args.append(("", part))

        roles = [role for role, _v in args if role]
        # **一項のアトムにだけ当てる。**
        #
        # 非対格かどうかが問題になるのは、参与者が一つしかない出来事である。
        # 他の格が並んでいる文はそれだけ内容が濃く、動作主を主題へ移す誤りの
        # 危険が上がる。実際「先週、通訳が会議へ同行した」の 通訳 は人であり
        # 動作主だが、接尾辞の表には載らない。表で拾えないものは当てない。
        if roles != ["主体"]:
            return match.group(0)
        if _is_stative(sentence, match.group("pred")):
            return match.group(0)

        patched: list[tuple[str, str]] = []
        moved = False
        for role, value in args:
            if (
                role == "主体"
                and value
                and not value.startswith("?")
                and _particle_after(sentence, value) == "が"
                and not is_animate(value)
            ):
                patched.append(("対象", value))
                moved = True
            else:
                patched.append((role, value))
        if not moved:
            return match.group(0)
        rendered = ", ".join(v if not r else f"{r}={v}" for r, v in patched)
        return f"{match.group('pred')}({rendered})"

    return _ATOM.sub(rewrite, jir)
