"""R6 の決定リストを gold へ適用する。

**経験則を当てるのではない。** `docs/contract/r6-decisions.json` は
17 述語を一つずつ読んで下した判断であり、この scripts はその判断を
機械的に反映するだけである。リストに無い述語には触れない。

```text
点灯 / 作動 / 溢れる / 折れる / 成立 / 認可 / 有給休暇認可   主体 -> 対象
到着 / 帰宅 / 受け付ける / 許す / 保留 / 特権実行 / 管理職就任  主体 のまま（動作主）
認証基盤管理者 / 事前承認あり / 開発部所属                    主体 のまま（一項の類別述語）
```

`主体` を `対象` へ移すのは、その述語のアトムに `対象` が無いときだけである。
既に `対象` があるなら、その `主体` は動作主であり、決定は当たらない。

    python3 scripts/apply_r6_decisions.py --dry-run
    python3 scripts/apply_r6_decisions.py --apply
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.jir.annotation_contract import normalize_record, violations
from kotowake.jir.ast import AstDocument

ROOT = Path(__file__).resolve().parent.parent
DECISIONS = ROOT / "docs/contract/r6-decisions.json"

# 書き換えを禁じる。evaluation_v2 は別スクリプトが新しい版として作り直す。
SEALED = ("v2_eval_phaseA", "blind_v2", "/blind", "phaseA", "evaluation_v2/")
MANIFEST_ROOTS = ("docs/evaluation", "examples/evaluation_v2")

_ATOM = re.compile(r"(?P<pred>[^\s(){}=,]+)\((?P<args>[^()]*)\)")
_HEX64 = re.compile(r"\A[0-9a-f]{64}\Z")


def moved_predicates() -> dict[str, str]:
    """役割を移すと決めた述語だけを返す。"""
    data = json.loads(DECISIONS.read_text(encoding="utf-8"))
    return {
        entry["predicate"]: entry["role"]
        for entry in data["decisions"]
        if entry["role"] != "主体"
    }


def apply_decisions(jir: str, table: dict[str, str]) -> str:
    """決定リストにある述語の `主体` を、決めた役割へ移す。"""

    def rewrite(match: re.Match[str]) -> str:
        target = table.get(match.group("pred"))
        if not target:
            return match.group(0)
        args = []
        for part in match.group("args").split(","):
            part = part.strip()
            if not part:
                continue
            if "=" in part:
                role, value = part.split("=", 1)
                args.append((role.strip(), value.strip()))
            else:
                args.append(("", part))
        if any(role == target for role, _v in args):
            # 既にその役割がある。移す先が埋まっているので触らない。
            return match.group(0)
        if not any(role == "主体" for role, _v in args):
            return match.group(0)
        patched = [(target if role == "主体" else role, value) for role, value in args]
        rendered = ", ".join(v if not r else f"{r}={v}" for r, v in patched)
        return f"{match.group('pred')}({rendered})"

    return _ATOM.sub(rewrite, jir)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned_digests() -> set[str]:
    found: set[str] = set()

    def walk(value) -> None:
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str) and _HEX64.match(value.removeprefix("sha256:")):
            found.add(value.removeprefix("sha256:"))

    for name in MANIFEST_ROOTS:
        base = ROOT / name
        if not base.exists():
            continue
        for path in base.rglob("*.json"):
            try:
                walk(json.loads(path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                continue
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description="R6 の決定を gold へ反映する")
    ap.add_argument("--root", default="examples")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--manifest", default="docs/contract/r6-migration.json")
    args = ap.parse_args()
    if args.apply == args.dry_run:
        ap.error("--apply か --dry-run のどちらか一方を指定する")

    table = moved_predicates()
    pinned = pinned_digests()
    totals = Counter()
    files: list[dict] = []
    held: list[str] = []

    for path in sorted(Path(args.root).rglob("*.jsonl")):
        label = path.as_posix()
        if any(bad in label for bad in SEALED) or sha256_of(path) in pinned:
            held.append(label)
            continue
        out_lines: list[str] = []
        changed = broke = records = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                out_lines.append(line)
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                out_lines.append(line)
                continue
            gold = str(record.get("target_jir") or "")
            if not gold:
                out_lines.append(line)
                continue
            records += 1
            new_gold = apply_decisions(gold, table)
            if new_gold != gold:
                try:
                    AstDocument.from_jir_text(new_gold)
                except Exception:
                    broke += 1
                    out_lines.append(line)
                    continue
                record["target_jir"] = new_gold
                # AST / logic_result / trace も同じ形へ揃える。
                normalize_record(record)
                _sync_ast(record, table)
                changed += 1
            out_lines.append(json.dumps(record, ensure_ascii=False))

        totals["records"] += records
        totals["changed"] += changed
        totals["parse_break"] += broke
        entry = {
            "path": label,
            "records": records,
            "changed": changed,
            "parse_break": broke,
            "sha256_before": sha256_of(path),
        }
        if args.apply and changed:
            path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            entry["sha256_after"] = sha256_of(path)
            entry["violations_after"] = sum(
                1
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
                and violations(str(json.loads(line).get("target_jir") or ""))
            )
        files.append(entry)

    for entry in files:
        if entry["changed"]:
            print(
                f"{Path(entry['path']).name:<44}{entry['records']:6d} 件"
                f"  書換 {entry['changed']}"
            )
    print()
    print(
        f"合計 {totals['records']} 件 / 書換 {totals['changed']}"
        f" / parse 破壊 {totals['parse_break']}"
    )
    print(f"据え置き（封緘済み / manifest 参照）: {len(held)} ファイル")
    print(f"移す述語: {sorted(table)}")

    if args.apply:
        out = Path(args.manifest)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "schema_version": "kotowake.r6-migration.v1",
                    "decisions": str(DECISIONS.relative_to(ROOT)),
                    "moved_predicates": table,
                    "migrated_at": datetime.now(timezone.utc).isoformat(),
                    "totals": dict(totals),
                    "files": [e for e in files if e["changed"]],
                    "held": held,
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        print(f"manifest: {out}")
    return 0


def _sync_ast(record: dict, table: dict[str, str]) -> None:
    """保存された AST の役割も同じ決定で移す。JIR から作り直さない。"""

    def walk(value):
        if isinstance(value, dict):
            out = {k: walk(v) for k, v in value.items()}
            name = out.get("predicate")
            roles = out.get("roles")
            target = table.get(name) if isinstance(name, str) else None
            if target and isinstance(roles, dict) and "主体" in roles and target not in roles:
                moved = {}
                for role, item in roles.items():
                    moved[target if role == "主体" else role] = item
                out["roles"] = moved
            return out
        if isinstance(value, list):
            return [walk(v) for v in value]
        return value

    if record.get("target_ast"):
        record["target_ast"] = walk(record["target_ast"])


if __name__ == "__main__":
    raise SystemExit(main())
