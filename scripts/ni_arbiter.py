"""「に」の役割を裁定する最小の裁定器を測る（段階 4 の下限）。

## 何を測るのか

段階 2 で「に」限定の選択ゲートが開いた（dev_v4 で 62 件、到達可能な純増 4、
破壊しうる件 5）。**そこで実際に純増が取れるか**を、まず学習なしで測る。

裁定器は train の周辺分布だけを使う。

```text
train_v5 の「に」スロット   対象 59% / 主体 38% / 相手 2%
```

述語ごとの項構造は使わない（train の述語 29 種に対し dev_v4 は 34 種で、
84% が train に存在しないため引けない）。**まず下限を知る。**
これを超えられない学習器なら、学習した意味が無い。

    python3 scripts/ni_arbiter.py --report docs/reports/v2-ni-arbiter.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.evaluation.v2 import evaluate_jir_prediction
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.typed_candidates import particle_after

_ATOM = re.compile(r"(?P<pred>[^\s(){}=,]+)\((?P<args>[^()]*)\)")


def ni_marginal(path: Path) -> tuple[str, Counter]:
    """train の gold から「に」スロットの周辺分布を作る。"""
    counts: Counter = Counter()
    if not path.is_file():
        return "対象", counts
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        sentence = str(record["input"])
        for match in _ATOM.finditer(str(record.get("target_jir") or "")):
            for part in match.group("args").split(","):
                part = part.strip()
                if "=" not in part:
                    continue
                role, value = part.split("=", 1)
                value = value.strip()
                if not value or value.startswith("?"):
                    continue
                if particle_after(sentence, value) == "に":
                    counts[role.strip()] += 1
    best = counts.most_common(1)[0][0] if counts else "対象"
    return best, counts


def relabel_ni(sentence: str, jir: str, role: str) -> str:
    """「に」に付いた値の役割を、裁定した役割へ揃える。"""

    def rewrite(match: re.Match[str]) -> str:
        args: list[tuple[str, str]] = []
        for part in match.group("args").split(","):
            part = part.strip()
            if not part:
                continue
            if "=" in part:
                key, value = part.split("=", 1)
                args.append((key.strip(), value.strip()))
            else:
                args.append(("", part))
        patched: list[tuple[str, str]] = []
        moved = False
        for key, value in args:
            if (
                key
                and value
                and not value.startswith("?")
                and particle_after(sentence, value) == "に"
                and key != role
                and not any(k == role for k, _v in args)
            ):
                patched.append((role, value))
                moved = True
            else:
                patched.append((key, value))
        if not moved:
            return match.group(0)
        rendered = ", ".join(v if not k else f"{k}={v}" for k, v in patched)
        return f"{match.group('pred')}({rendered})"

    return _ATOM.sub(rewrite, jir)


def content(gold: str, jir: str) -> bool:
    try:
        return bool(evaluate_jir_prediction(gold, jir).content_match)
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="「に」裁定器の下限を測る")
    ap.add_argument("--dataset", default="examples/v2_dev_v4.jsonl")
    ap.add_argument("--train", default="examples/v2_corpus_train_v5.jsonl")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    role, marginal = ni_marginal(Path(args.train))
    rows = [
        json.loads(x)
        for x in Path(args.dataset).read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

    before = after = fixed = broke = touched = 0
    by_predicate: dict[str, Counter] = defaultdict(Counter)
    for record in rows:
        sentence = str(record["input"])
        gold = str(record["target_jir"])
        try:
            rule = natural_to_jir(sentence)
        except Exception:
            rule = ""
        arbitrated = relabel_ni(sentence, rule, role)
        if arbitrated != rule:
            touched += 1
        was, now = content(gold, rule), content(gold, arbitrated)
        before += int(was)
        after += int(now)
        fixed += int(now and not was)
        broke += int(was and not now)
        if now != was:
            for match in _ATOM.finditer(rule):
                by_predicate[match.group("pred")]["直り" if now else "壊れ"] += 1

    total = sum(marginal.values()) or 1
    lines = [
        "# 「に」裁定器の下限 — 学習なし（train の周辺分布のみ）",
        "",
        f"データ: `{args.dataset}`  {len(rows)} 件",
        f"周辺分布の出所: `{args.train}`",
        "",
        "```text",
        f"train の「に」スロット {sum(marginal.values())} 件",
    ]
    for name, count in marginal.most_common(5):
        lines.append(f"  {name:<6}{count:5d}  {count / total:.0%}")
    lines += [
        f"裁定 : すべての「に」を {role} にする",
        "```",
        "",
        "```text",
        f"書き換えた文書  {touched}/{len(rows)}",
        f"content 前 {before} / 後 {after}",
        f"  直り {fixed} / 壊れ {broke}",
        "```",
        "",
    ]
    if broke == 0 and fixed > 0:
        lines += [
            "**break 0 かつ純増。** 学習なしの下限でゲート 4 の条件を満たす。",
            "学習器はこれを超えて初めて意味を持つ。",
            "",
        ]
    elif fixed <= broke:
        lines += [
            f"**純増しない**（直り {fixed} / 壊れ {broke}）。",
            "周辺分布だけでは足りない。述語ごとの項構造が要る。",
            "",
        ]
    else:
        lines += [
            f"純増するが破壊がある（直り {fixed} / 壊れ {broke}）。",
            "ゲート 4 は break 0 を求めるので、このままでは満たさない。",
            "棄権を入れて、確信のあるスロットだけ動かす必要がある。",
            "",
        ]

    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
