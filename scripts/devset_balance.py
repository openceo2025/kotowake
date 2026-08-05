"""開発評価セットの均衡を測る（G3b のゲート）。

```text
L0 の占有率        <= 30%
各能力層の件数      >= 50
同一テンプレート    <= 5%
述語 / 行           >= 1.0
契約 v1 適合        違反 0
封印済み集合との重複 0
```

## テンプレートの数え方

`(ast_family, 表層骨格)` を署名にする。表層骨格は、漢字・カタカナ・英数の
連なりを `◯` に潰し、ひらがなと記号を残したもの。

```text
検査担当0001が設備記録0001を点検した。 -> ◯が◯を◯した。
```

固有名と数値だけを変えた行は同じ署名になる。**1 箇所の修正が何十件も
同時に動く集合では、点数の上昇が表現力の拡大を意味しない。**

    python3 scripts/devset_balance.py examples/v2_dev_v3.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.jir.annotation_contract import violations
from kotowake.v2.corpus.profile import extract_predicates

ROOT = Path(__file__).resolve().parent.parent

L0_MAX_SHARE = 0.30
MIN_PER_LAYER = 50
MAX_TEMPLATE_SHARE = 0.05
MIN_PREDICATES_PER_ROW = 1.0

# 重複を許さない集合。封印済み・評価用。
ISOLATE_FROM = (
    "examples/v2_eval_phaseA.jsonl",
    "examples/evaluation_v2/20260805-v3/calibration.v2.jsonl",
    "examples/evaluation_v2/20260805-v3/internal_test.v2.jsonl",
    "examples/blind_v2/kotowake-blind-v2-20260801-v3.public.jsonl",
)

_CONTENT_RUN = re.compile(r"[一-鿿゠-ヿA-Za-z0-9０-９]+")


def skeleton(text: str) -> str:
    """表層骨格。内容語を潰し、ひらがなと記号だけ残す。"""
    return _CONTENT_RUN.sub("◯", unicodedata.normalize("NFKC", str(text)))


def normalized_input(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text)))


def ast_family(record: dict) -> str:
    meta = record.get("metadata") or {}
    return str(
        meta.get("ast_family_id")
        or record.get("ast_family_id")
        or record.get("target_jir", "")[:0]
    )


def load(path: Path) -> list[dict]:
    return [
        json.loads(x)
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="開発評価セットの均衡を測る")
    ap.add_argument("path")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    rows = load(Path(args.path))
    total = len(rows)
    capability = Counter(
        str((r.get("metadata") or {}).get("capability", "?")) for r in rows
    )
    templates = Counter(
        (ast_family(r), skeleton(r.get("input", ""))) for r in rows
    )
    predicates: set[str] = set()
    bad_contract = 0
    for record in rows:
        gold = str(record.get("target_jir") or "")
        predicates.update(extract_predicates(gold))
        if gold and violations(gold):
            bad_contract += 1

    mine = {normalized_input(r.get("input", "")) for r in rows}
    overlaps: dict[str, int] = {}
    for name in ISOLATE_FROM:
        path = ROOT / name
        if not path.is_file():
            continue
        theirs = {normalized_input(r.get("input", "")) for r in load(path)}
        overlaps[name] = len(mine & theirs)

    l0_share = capability.get("L0", 0) / total if total else 0.0
    worst_template, worst_count = (
        templates.most_common(1)[0] if templates else (("", ""), 0)
    )
    template_share = worst_count / total if total else 0.0
    per_row = len(predicates) / total if total else 0.0

    checks = [
        ("L0 の占有率 <= 30%", l0_share <= L0_MAX_SHARE, f"{l0_share:.1%}"),
        (
            "各層 >= 50 件",
            all(capability.get(f"L{i}", 0) >= MIN_PER_LAYER for i in range(0, 7)),
            ", ".join(f"L{i}={capability.get(f'L{i}', 0)}" for i in range(0, 7)),
        ),
        (
            "同一テンプレート <= 5%",
            template_share <= MAX_TEMPLATE_SHARE,
            f"{template_share:.1%}（{worst_count} 件 / 骨格 {worst_template[1][:28]}）",
        ),
        ("述語 / 行 >= 1.0", per_row >= MIN_PREDICATES_PER_ROW, f"{per_row:.2f}"),
        ("契約 v1 適合", bad_contract == 0, f"違反 {bad_contract}"),
        (
            "封印済み集合と重複なし",
            all(v == 0 for v in overlaps.values()),
            ", ".join(f"{Path(k).name}={v}" for k, v in overlaps.items()) or "対象なし",
        ),
    ]

    lines = [
        f"# 開発評価セットの均衡 — {Path(args.path).name}",
        "",
        f"件数: {total}  異なり述語: {len(predicates)}  テンプレート: {len(templates)}",
        "",
        "| ゲート | 判定 | 実測 |",
        "|---|---|---|",
    ]
    for name, ok, value in checks:
        lines.append(f"| {name} | {'OK' if ok else '**NG**'} | {value} |")

    lines += ["", "## 能力層", "", "```text"]
    for level in sorted(capability):
        lines.append(
            f"{level}: {capability[level]:4d}  {capability[level] / total:6.1%}"
        )
    lines += ["```", "", "## 多い表層骨格（上位 8）", "", "```text"]
    for (_family, shape), n in templates.most_common(8):
        lines.append(f"{n:4d}  {n / total:6.1%}  {shape[:56]}")
    lines += ["```", ""]

    text = "\n".join(lines)
    print(text)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    return 0 if all(ok for _n, ok, _v in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
