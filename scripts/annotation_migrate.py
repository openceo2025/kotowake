"""コーパスを JIR 注釈契約 v1 へ移行する。

    python3 scripts/annotation_migrate.py --dry-run
    python3 scripts/annotation_migrate.py --apply

## 書き換えるものと、書き換えないもの

```text
正規化（情報を変えない）  → 書き換える
    R1  提出する(主体=X) -> 提出(主体=X)
    R2  利用可能(対象=X) -> 利用(対象=X, 可能)

情報を足す必要がある差    → 書き換えない。隔離リストに載せる
    R4  値事実の追加は入力の解析が要る
```

**R4 を自動移行してはならない。** 値と名前を規則層から取って gold へ書けば、
gold は規則層の出力そのものになり、その gold で規則層を測っても何も測っていない。
隔離はスコアを下げる方向に働く。それでよい。

## 触らないもの

```text
凍結 PhaseA      消費済み。書き換えれば履歴が壊れる
blind            封緘中。gold は復号しない
```

`internal_test` は未消費の 1 回を残しているため、**中身を見ずに機械的にだけ**
書き換える（件数以外を報告しない）。書き換えなければ、契約 v1 の規則層を
契約 v0 の gold で測ることになり、その 1 回が無駄になる。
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

from kotowake.jir.annotation_contract import (
    CONTRACT_VERSION,
    normalize_jir,
    normalize_record,
    violations,
)
from kotowake.jir.ast import AstDocument

# 書き換えを禁じる。名前ではなくこの明示リストで弾く。
#
# evaluation_v2/ は build_contract_v1_artifacts.py が新しい版として作り直す。
# in-place で書き換えると policy が SHA で固定しているものが壊れる。
SEALED = ("v2_eval_phaseA", "blind_v2", "/blind", "phaseA", "evaluation_v2/")

# 中身を報告してはいけない（件数だけ）。
AGGREGATE_ONLY = ("internal_test",)

# manifest が hash で参照しているファイルも据え置く。
# 名前で推測せず、**manifest に載っている sha256 と実物を突き合わせて**決める。
MANIFEST_ROOTS = ("docs/evaluation", "examples/evaluation_v2")


_HEX64 = re.compile(r"\A[0-9a-f]{64}\Z")


def pinned_digests(root: Path) -> set[str]:
    """manifest 類に現れる sha256 を全部集める。

    接頭辞 `sha256:` を付ける manifest と付けない manifest が混在している。
    **接頭辞だけを見ると、付けていない側を取り逃す。**
    実際 `train-active-v3.boundary.json` の `source_sha256` は裸の hex で、
    それに気付かず据え置き対象から漏れていた。
    """
    found: set[str] = set()

    def walk(value) -> None:
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str):
            bare = value.removeprefix("sha256:")
            if _HEX64.match(bare):
                found.add(bare)

    for name in MANIFEST_ROOTS:
        base = root / name
        if not base.exists():
            continue
        for path in base.rglob("*.json"):
            try:
                walk(json.loads(path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                continue
    return found

# 量宣言が落ちている gold の目印。制約質問があるのに値事実が無い。
_CONSTRAINT_PREDICATES = (
    "以下", "以上", "未満", "超過", "以前", "以後", "日数以内",
)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def targets(root: Path, pinned: set[str]) -> tuple[list[Path], list[Path]]:
    """(書き換えるもの, 据え置くもの) を返す。"""
    movable: list[Path] = []
    held: list[Path] = []
    for path in sorted(root.rglob("*.jsonl")):
        text = path.as_posix()
        if any(bad in text for bad in SEALED):
            held.append(path)
            continue
        if sha256_of(path) in pinned:
            held.append(path)
            continue
        movable.append(path)
    return movable, held


def drops_quantity_declaration(gold: str) -> bool:
    """R4 に適合しない疑いがあるか。制約質問があるのに値事実が一つも無い。

    入力を読まずに判定するので「疑い」までしか言えない。
    宣言がそもそも無い文書もここに入る。だから書き換えず、隔離して人が見る。
    """
    try:
        document = AstDocument.from_jir_text(gold)
    except Exception:
        return False
    has_constraint = any(
        query.atom.predicate in _CONSTRAINT_PREDICATES for query in document.queries
    )
    if not has_constraint:
        return False
    has_value_fact = any(
        any(role == "値" for role, _value in fact.literal.atom.roles)
        for fact in document.facts
    )
    return not has_value_fact


def main() -> int:
    ap = argparse.ArgumentParser(description="注釈契約 v1 への移行")
    ap.add_argument("--root", default="examples")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--manifest", default="docs/contract/jir-annotation-contract-v1.migration.json")
    ap.add_argument("--quarantine", default="docs/contract/contract-v1-quarantine.json")
    args = ap.parse_args()
    if args.apply == args.dry_run:
        ap.error("--apply か --dry-run のどちらか一方を指定する")

    repo_root = Path(__file__).resolve().parent.parent
    pinned = pinned_digests(repo_root)
    movable, held_files = targets(Path(args.root), pinned)

    files: list[dict] = []
    quarantine: dict[str, list[str]] = {}
    totals = Counter()

    for path in movable:
        label = path.as_posix()
        aggregate_only = any(k in label for k in AGGREGATE_ONLY)
        lines = path.read_text(encoding="utf-8").splitlines()
        out_lines: list[str] = []
        changed = bad_before = parse_break = 0
        held: list[str] = []
        records = 0

        for line in lines:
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
            if violations(gold):
                bad_before += 1
            new_gold = normalize_jir(gold)
            if new_gold != gold:
                try:
                    AstDocument.from_jir_text(new_gold)
                except Exception:
                    parse_break += 1
                    out_lines.append(line)
                    continue
            if normalize_record(record):
                changed += 1
            new_gold = str(record.get("target_jir") or "")
            if drops_quantity_declaration(new_gold):
                held.append(str(record.get("id", "")))
            metadata = record.get("metadata")
            if isinstance(metadata, dict):
                metadata["annotation_contract"] = CONTRACT_VERSION
            else:
                record["annotation_contract"] = CONTRACT_VERSION
            out_lines.append(json.dumps(record, ensure_ascii=False))

        before_sha = sha256_of(path)
        entry = {
            "path": label,
            "records": records,
            "violations_before": bad_before,
            "rewritten": changed,
            "parse_break": parse_break,
            "quarantined": len(held),
            "sha256_before": before_sha,
            "aggregate_only": aggregate_only,
        }
        totals["records"] += records
        totals["violations_before"] += bad_before
        totals["rewritten"] += changed
        totals["parse_break"] += parse_break
        totals["quarantined"] += len(held)
        if held and not aggregate_only:
            quarantine[label] = held

        if args.apply:
            path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            entry["sha256_after"] = sha256_of(path)
            entry["violations_after"] = sum(
                1
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
                and violations(str(json.loads(line).get("target_jir") or ""))
            )
            totals["violations_after"] += entry["violations_after"]
        files.append(entry)

    print(f"{'ファイル':<46}{'件数':>7}{'違反前':>8}{'書換':>7}{'隔離':>6}")
    for entry in files:
        name = Path(entry["path"]).name
        if entry["aggregate_only"]:
            name += " (件数のみ)"
        print(
            f"{name:<46}{entry['records']:>7}{entry['violations_before']:>8}"
            f"{entry['rewritten']:>7}{entry['quarantined']:>6}"
        )
    print()
    print(
        f"合計 {totals['records']} 件 / 違反前 {totals['violations_before']}"
        f" / 書換 {totals['rewritten']} / 隔離 {totals['quarantined']}"
        f" / parse 破壊 {totals['parse_break']}"
    )
    print()
    print(f"据え置き（封緘済み / manifest が hash で参照）: {len(held_files)} ファイル")
    for path in held_files:
        print(f"  {path.as_posix()}")
    if args.apply:
        print(f"違反後 {totals['violations_after']}")

    if args.apply:
        manifest = {
            "schema_version": "kotowake.annotation-migration.v1",
            "annotation_contract": CONTRACT_VERSION,
            "migrated_at": datetime.now(timezone.utc).isoformat(),
            "totals": dict(totals),
            "files": files,
            "sealed_excluded": list(SEALED),
            "aggregate_only": list(AGGREGATE_ONLY),
            "held_at_v0": [p.as_posix() for p in held_files],
        }
        out = Path(args.manifest)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        held_out = Path(args.quarantine)
        held_out.write_text(
            json.dumps(
                {
                    "schema_version": "kotowake.contract-quarantine.v1",
                    "annotation_contract": CONTRACT_VERSION,
                    "reason": "R4 未適合の疑い。自動移行すると gold が規則層の出力になる",
                    "excluded_from_scoring": True,
                    "counts": {k: len(v) for k, v in quarantine.items()},
                    "ids": quarantine,
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        print(f"manifest : {out}")
        print(f"隔離     : {held_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
