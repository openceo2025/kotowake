"""固定済み成果物を、R6 の決定を反映した版として作り直す。

`build_contract_v1_artifacts.py` と同じ理由で in-place にしない。
policy が SHA で固定しているものを黙って書き換えれば、固定の意味が消える。

```text
examples/v2_corpus_train_v4.jsonl        -> _v5.jsonl        + boundary manifest
examples/evaluation_v2/20260805-v3/      -> 20260806-v4/     + materialization audit
```

内容の書き換えは `docs/contract/r6-decisions.json` の決定に限る。
経験則は当てない。

    python3 scripts/build_r6_artifacts.py --apply
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from apply_r6_decisions import _sync_ast, apply_decisions, moved_predicates

from kotowake.jir.annotation_contract import CONTRACT_VERSION, normalize_record
from kotowake.v2.eval_boundaries import build_boundary_manifest
from kotowake.v2.eval_materialize import (
    _audit_commitment,
    load_materialization_audit,
)

ROOT = Path(__file__).resolve().parent.parent
CONTRACT = f"{CONTRACT_VERSION}+R6"

TRAIN_SOURCE = ROOT / "examples/v2_corpus_train_v4.jsonl"
TRAIN_TARGET = ROOT / "examples/v2_corpus_train_v5.jsonl"
TRAIN_BOUNDARY = ROOT / "docs/evaluation/v2-boundaries/train-active-v5.boundary.json"
TRAIN_DATASET_ID = "active-train-v5"

EVAL_SOURCE = ROOT / "examples/evaluation_v2/20260805-v3"
EVAL_TARGET = ROOT / "examples/evaluation_v2/20260806-v4"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def migrate(source: Path, table: dict[str, str]) -> tuple[list[dict], int]:
    rows: list[dict] = []
    changed = 0
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        gold = str(record.get("target_jir") or "")
        if gold:
            new_gold = apply_decisions(gold, table)
            if new_gold != gold:
                record["target_jir"] = new_gold
                normalize_record(record)
                _sync_ast(record, table)
                changed += 1
        metadata = record.get("metadata")
        if isinstance(metadata, dict):
            metadata["annotation_contract"] = CONTRACT
        else:
            record["annotation_contract"] = CONTRACT
        rows.append(record)
    return rows, changed


def write_rows(rows: list[dict], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="R6 反映版の固定成果物を作る")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    table = moved_predicates()
    train_rows, train_changed = migrate(TRAIN_SOURCE, table)
    print(f"train : {len(train_rows)} 件 / 書換 {train_changed}")

    audit = load_materialization_audit(EVAL_SOURCE / "materialization-audit.json")
    migrated: dict[str, list[dict]] = {}
    for name in ("calibration.v2.jsonl", "internal_test.v2.jsonl"):
        rows, changed = migrate(EVAL_SOURCE / name, table)
        migrated[name] = rows
        print(f"{name}: {len(rows)} 件 / 書換 {changed}")

    if not args.apply:
        print("\n--apply を付けると書き出す。eval_policy.py への pin は手で足すこと。")
        return 0

    write_rows(train_rows, TRAIN_TARGET)
    manifest = build_boundary_manifest(
        train_rows,
        role="train",
        dataset_id=TRAIN_DATASET_ID,
        source_sha256="sha256:" + sha256_of(TRAIN_TARGET),
    )
    TRAIN_BOUNDARY.parent.mkdir(parents=True, exist_ok=True)
    TRAIN_BOUNDARY.write_text(
        json.dumps(manifest.to_jsonable(), ensure_ascii=False, sort_keys=True, indent=2)
        + "\n",
        encoding="utf-8",
    )

    EVAL_TARGET.mkdir(parents=True, exist_ok=True)
    for name, rows in migrated.items():
        write_rows(rows, EVAL_TARGET / name)
    for name in ("calibration.candidates.jsonl", "internal_test.candidates.jsonl"):
        source = EVAL_SOURCE / name
        if source.is_file():
            shutil.copy2(source, EVAL_TARGET / name)

    unsigned = {k: v for k, v in audit.items() if k != "audit_sha256"}
    unsigned["annotation_contract"] = CONTRACT
    unsigned["derived_from"] = {
        "package": EVAL_SOURCE.name,
        "audit_sha256": audit["audit_sha256"],
    }
    outputs = dict(unsigned.get("outputs") or {})
    for key, name in (
        ("calibration_v2", "calibration.v2.jsonl"),
        ("internal_v2", "internal_test.v2.jsonl"),
    ):
        entry = dict(outputs.get(key) or {})
        entry["file"] = name
        entry["count"] = len(migrated[name])
        entry["sha256"] = "sha256:" + sha256_of(EVAL_TARGET / name)
        outputs[key] = entry
    unsigned["outputs"] = outputs
    signed = dict(unsigned)
    signed["audit_sha256"] = _audit_commitment(unsigned)
    (EVAL_TARGET / "materialization-audit.json").write_text(
        json.dumps(signed, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    load_materialization_audit(EVAL_TARGET / "materialization-audit.json")

    print()
    print(f"train sha256        : {sha256_of(TRAIN_TARGET)}")
    print(f"train boundary      : {manifest.to_jsonable()['manifest_sha256']}")
    print(f"calibration sha256  : {sha256_of(EVAL_TARGET / 'calibration.v2.jsonl')}")
    print(f"audit commitment    : {signed['audit_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
