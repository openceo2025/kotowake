"""「に」の役割を、対象が空いているアトムでだけ裁定する。

## どこから来た規則か

train の gold で「に」に付いた項の役割を数えると、

```text
対象 372 (59%)   主体 240 (38%)   相手 14 (2%)   方向 8 (1%)
```

既定の `相手` は**最も少ない読み**である。だが既定を `対象` に変えてはならない。
「太郎が花子に本を渡した」の 花子 は相手であり、AGENTS.md §17 Case 1 がそれを正とする。
実際に既定を変えると 23 件のテストが落ちた。

分布が言っているのは「に格が対象になる形が多い」ことであって、
「に格は対象である」ことではない。**を格が既に対象を埋めているなら、に格は相手である。**
空いているときだけ、に格が対象を埋める。

```text
渡す(主体=太郎, 相手=花子, 対象=本)   対象は埋まっている -> 触らない
記載(相手=台帳)                        対象が空いている   -> 記載(対象=台帳)
```

## 出荷していない

これは train から学んだ**最小の裁定器**であり、学習器が超えるべき下限である。
**規則層には入れていない。**

実測（`docs/reports/v2-role-repair.md`）:

```text
dev_v4（設計に使っていない） 直り 2 / 壊れ 0
calibration                  直り 0 / 壊れ 0
```

採点上は break 0 だが、採点していないところで壊す。

```text
太郎は席にいる          -> 居る(主体=太郎, 対象=席)     席 は場所である
憲法には納税の義務がある -> 義務(対象=憲法)             憲法 は場所である
```

どちらもテストが捕まえた。**測っていない誤りを抱えて +2 を取ることはしない。**
場所を指す「に」と対象を指す「に」の区別には述語ごとの項構造が要り、
それは CLAUDE.md §2.2 が NN 補助と名指しした残差そのものである。
"""

from __future__ import annotations

import re
import unicodedata

_ATOM = re.compile(r"(?P<pred>[^\s(){}=,]+)\((?P<args>[^()]*)\)")
_PARTICLES = ("から", "まで", "が", "を", "に", "へ", "で", "と")


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text))


def _particle_after(sentence: str, value: str) -> str:
    text = _normalize(sentence)
    target = _normalize(value)
    if not target:
        return ""
    index = text.find(target)
    while index >= 0:
        tail = text[index + len(target) :]
        for particle in _PARTICLES:
            if tail.startswith(particle):
                return particle
        index = text.find(target, index + 1)
    return ""


def arbitrate_ni(sentence: str, jir: str) -> str:
    """対象が空いているアトムで、「に」に付いた項を対象にする。"""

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
        if any(role == "対象" for role, _v in args):
            return match.group(0)

        patched: list[tuple[str, str]] = []
        moved = False
        for role, value in args:
            if (
                not moved
                and role
                and value
                and not value.startswith("?")
                and _particle_after(sentence, value) == "に"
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
