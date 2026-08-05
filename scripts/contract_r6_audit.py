"""R6（主体は動作主）に反する疑いのある gold を数え、隔離リストへ出す。

**書き換えない。** 非動作主かどうかを表層から当てる手掛かりの精度は
train 90.7% / held-out dev_v4 86.4% であり、13% の誤りを gold へ入れる
わけにはいかない。疑いを列挙して、決定として再注釈する対象を示すだけである。

    python3 scripts/contract_r6_audit.py --report docs/reports/v2-contract-r6-audit.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.jir.annotation_contract import CONTRACT_VERSION
from kotowake.v2.typed_candidates import is_stative, particle_after

_ATOM = re.compile(r"(?P<pred>[^\s(){}=,]+)\((?P<args>[^()]*)\)")

# 読まない集合。旧版の評価パッケージも見ない（決着前の写しであり、
# 挙げても「もう直した箇所」を毎回並べるだけになる）。
FORBIDDEN = (
    "v2_eval_phaseA",
    "blind",
    "20260801-v1",
    "20260801-v2",
    "20260805-v3",
)

DECISIONS = Path(__file__).resolve().parent.parent / "docs/contract/r6-decisions.json"


def decided_predicates() -> set[str]:
    """既に判断を下した述語。挙げるのは**まだ決めていないもの**だけである。

    決定済みを挙げ続ければ、監査は「直すべき箇所」ではなく
    「条件に当たる箇所」の一覧になり、読む理由が無くなる。
    """
    if not DECISIONS.is_file():
        return set()
    data = json.loads(DECISIONS.read_text(encoding="utf-8"))
    return {entry["predicate"] for entry in data["decisions"]}


def undecided_slots(sentence: str, jir: str) -> list[tuple[str, str]]:
    """まだ判断していない述語のスロットだけを返す。"""
    decided = decided_predicates()
    return [
        (predicate, value)
        for predicate, value in suspect_slots(sentence, jir)
        if predicate not in decided
    ]


def suspect_slots(sentence: str, jir: str) -> list[tuple[str, str]]:
    """R6 に反する疑いのある (述語, 値)。

    条件: 「が」に付く項が `主体` で、同じアトムに `対象` が無く、
          述語が状態述語でもない。**疑いであって断定ではない。**
          非対格でない自動詞（「太郎が走る」）もここに入る。
    """
    out: list[tuple[str, str]] = []
    for match in _ATOM.finditer(jir):
        args = []
        for part in match.group("args").split(","):
            part = part.strip()
            if "=" in part:
                role, value = part.split("=", 1)
                args.append((role.strip(), value.strip()))
        if any(role == "対象" for role, _v in args):
            continue
        if is_stative(sentence, match.group("pred")):
            continue
        for role, value in args:
            if (
                role == "主体"
                and value
                and not value.startswith("?")
                and particle_after(sentence, value) == "が"
            ):
                out.append((match.group("pred"), value))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="R6 違反の疑いを数える")
    ap.add_argument("--root", default="examples")
    ap.add_argument("--report", default="")
    ap.add_argument("--quarantine", default="docs/contract/contract-r6-quarantine.json")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    per_file: Counter = Counter()
    predicates: dict[str, Counter] = defaultdict(Counter)
    held: dict[str, list[str]] = defaultdict(list)
    scanned: Counter = Counter()

    for path in sorted(Path(args.root).rglob("*.jsonl")):
        label = path.as_posix()
        if any(bad in label for bad in FORBIDDEN):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            gold = str(record.get("target_jir") or "")
            sentence = str(record.get("input") or "")
            if not gold or not sentence:
                continue
            scanned[label] += 1
            found = undecided_slots(sentence, gold)
            if found:
                per_file[label] += 1
                held[label].append(str(record.get("id", "")))
                for predicate, _value in found:
                    predicates[label][predicate] += 1

    lines = [
        "# R6 監査 — 「主体は動作主」に反する疑いのある gold",
        "",
        f"契約: `{CONTRACT_VERSION}` + R6",
        "",
        "疑いの条件: 「が」に付く項が `主体` で、同じアトムに `対象` が無く、",
        "述語が状態述語でもない。**疑いであって断定ではない**",
        "（非対格でない自動詞もここに入る）。",
        "",
        "| ファイル | 走査 | 疑い | 述語（上位） |",
        "|---|---|---|---|",
    ]
    for label in sorted(per_file, key=lambda k: -per_file[k]):
        top = ", ".join(
            f"{name}×{n}" for name, n in predicates[label].most_common(4)
        )
        lines.append(
            f"| {Path(label).name} | {scanned[label]} | {per_file[label]} | {top} |"
        )
    lines += [
        "",
        f"合計 {sum(per_file.values())} 行 / 走査 {sum(scanned.values())} 行",
        "",
        "## 扱い",
        "",
        "```text",
        "書き換えない  手掛かりの精度は train 90.7% / dev_v4 86.4%。",
        "              13% の誤りを gold へ入れることになる",
        "隔離する      採点の分母から外し、決定として再注釈する対象を示す",
        "```",
        "",
    ]

    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    if args.write:
        out = Path(args.quarantine)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "schema_version": "kotowake.contract-quarantine.v1",
                    "annotation_contract": f"{CONTRACT_VERSION}+R6",
                    "reason": "R6（主体は動作主）に反する疑い。経験則で書き換えず再注釈する",
                    "excluded_from_scoring": True,
                    "counts": {k: len(v) for k, v in held.items()},
                    "ids": dict(held),
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        print(f"隔離: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
