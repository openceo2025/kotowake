"""固定済みの成果物を、注釈契約 v1 の版として作り直す。

    python3 scripts/build_contract_v1_artifacts.py --apply

## なぜ in-place で書き換えないのか

train と calibration は policy から **SHA-256 で固定**されている。
中身を書き換えれば、その固定が壊れる。壊れた固定を後から合わせ直すのは、
「成果物を黙って差し替えられない」という仕組みを自分で無効にすることである。

だから新しい版を作り、`eval_policy.py` に**新しい行として**足す。
差分がレビューに乗り、旧版はそのまま残る。

```text
examples/v2_corpus_train_v3.jsonl        -> _v4.jsonl        + boundary manifest
examples/evaluation_v2/20260801-v2/      -> 20260805-v3/     + materialization audit
```

## internal_test の扱い

未消費の 1 回を残しているので、**中身を見ずに機械的にだけ**書き換える。
件数と hash 以外を出力しない。書き換えなければ、契約 v1 の規則層を
契約 v0 の gold で測ることになり、その 1 回が無駄になる。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kotowake.jir.annotation_contract import CONTRACT_VERSION, normalize_record
from kotowake.v2.eval_boundaries import build_boundary_manifest
from kotowake.v2.eval_materialize import (
    MATERIALIZATION_AUDIT_VERSION,
    load_materialization_audit,
)

ROOT = Path(__file__).resolve().parent.parent

TRAIN_SOURCE = ROOT / "examples/v2_corpus_train_v3.jsonl"
TRAIN_TARGET = ROOT / "examples/v2_corpus_train_v4.jsonl"
TRAIN_BOUNDARY = ROOT / "docs/evaluation/v2-boundaries/train-active-v4.boundary.json"
TRAIN_DATASET_ID = "active-train-v4"

EVAL_SOURCE = ROOT / "examples/evaluation_v2/20260801-v2"
EVAL_TARGET = ROOT / "examples/evaluation_v2/20260805-v3"
QUARANTINE_OUT = ROOT / "docs/contract/contract-v1-quarantine-eval.json"

# 制約質問があるのに値事実が無い gold は R4 未適合の疑い。
# 入力を読まずに判定するので「疑い」までしか言えない。だから書き換えず隔離する。
_CONSTRAINT_PREDICATES = ("以下", "以上", "未満", "超過", "以前", "以後", "日数以内")


def drops_quantity_declaration(gold: str) -> bool:
    from kotowake.jir.ast import AstDocument

    try:
        document = AstDocument.from_jir_text(gold)
    except Exception:
        return False
    if not any(
        query.atom.predicate in _CONSTRAINT_PREDICATES for query in document.queries
    ):
        return False
    return not any(
        any(role == "値" for role, _v in fact.literal.atom.roles)
        for fact in document.facts
    )


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def migrate_rows(source: Path) -> tuple[list[dict], int]:
    """gold を契約 v1 へ正規化し、行に契約の版を刻む。"""
    rows: list[dict] = []
    changed = 0
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if normalize_record(record):
            changed += 1
        metadata = record.get("metadata")
        if isinstance(metadata, dict):
            metadata["annotation_contract"] = CONTRACT_VERSION
        else:
            record["annotation_contract"] = CONTRACT_VERSION
        rows.append(record)
    return rows, changed


def write_rows(rows: list[dict], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def build_train(apply: bool) -> dict:
    rows, changed = migrate_rows(TRAIN_SOURCE)
    if not apply:
        return {"records": len(rows), "rewritten": changed, "applied": False}
    write_rows(rows, TRAIN_TARGET)
    manifest = build_boundary_manifest(
        rows,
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
    return {
        "records": len(rows),
        "rewritten": changed,
        "applied": True,
        "dataset_sha256": sha256_of(TRAIN_TARGET),
        "boundary_commitment": manifest.to_jsonable()["manifest_sha256"],
    }


def build_eval(apply: bool) -> dict:
    audit = load_materialization_audit(EVAL_SOURCE / "materialization-audit.json")
    result: dict = {"splits": {}}
    migrated: dict[str, list[dict]] = {}
    quarantine: dict[str, list[str]] = {}
    quarantine_counts: dict[str, int] = {}

    for name in ("calibration.v2.jsonl", "internal_test.v2.jsonl"):
        rows, changed = migrate_rows(EVAL_SOURCE / name)
        migrated[name] = rows
        result["splits"][name] = {"records": len(rows), "rewritten": changed}
        held = [
            str(row.get("id", ""))
            for row in rows
            if drops_quantity_declaration(str(row.get("target_jir") or ""))
        ]
        quarantine_counts[name] = len(held)
        # internal_test は未消費の 1 回を残しているので件数だけ。
        if held and "internal" not in name:
            quarantine[name] = held
        result["splits"][name]["quarantined"] = len(held)
    if not apply:
        result["applied"] = False
        return result

    QUARANTINE_OUT.parent.mkdir(parents=True, exist_ok=True)
    QUARANTINE_OUT.write_text(
        json.dumps(
            {
                "schema_version": "kotowake.contract-quarantine.v1",
                "annotation_contract": CONTRACT_VERSION,
                "package": EVAL_TARGET.name,
                "reason": "R4 未適合の疑い。自動移行すると gold が規則層の出力になる",
                "excluded_from_scoring": True,
                "counts": quarantine_counts,
                "ids": quarantine,
                "aggregate_only": ["internal_test.v2.jsonl"],
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )

    EVAL_TARGET.mkdir(parents=True, exist_ok=True)
    for name, rows in migrated.items():
        write_rows(rows, EVAL_TARGET / name)
    for name in ("calibration.candidates.jsonl", "internal_test.candidates.jsonl"):
        source = EVAL_SOURCE / name
        if source.is_file():
            shutil.copy2(source, EVAL_TARGET / name)

    # audit を作り直す。outputs の hash と件数を新しい実物へ合わせ、
    # 由来（どの audit から派生したか）と契約の版を残す。
    unsigned = {k: v for k, v in audit.items() if k != "audit_sha256"}
    unsigned["annotation_contract"] = CONTRACT_VERSION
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

    from kotowake.v2.eval_materialize import _audit_commitment

    signed = dict(unsigned)
    signed["audit_sha256"] = _audit_commitment(unsigned)
    (EVAL_TARGET / "materialization-audit.json").write_text(
        json.dumps(signed, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    # 作った直後に自己検証を通す。通らないものを置いて帰らない。
    load_materialization_audit(EVAL_TARGET / "materialization-audit.json")

    result["applied"] = True
    result["audit_commitment"] = signed["audit_sha256"]
    result["schema_version"] = MATERIALIZATION_AUDIT_VERSION
    for key, name in (
        ("calibration_v2", "calibration.v2.jsonl"),
        ("internal_v2", "internal_test.v2.jsonl"),
    ):
        result["splits"][name]["sha256"] = sha256_of(EVAL_TARGET / name)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="契約 v1 版の固定成果物を作る")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    train = build_train(args.apply)
    evaluation = build_eval(args.apply)

    print("train:")
    for key, value in train.items():
        print(f"  {key}: {value}")
    print("evaluation:")
    print(f"  applied: {evaluation.get('applied')}")
    for name, info in evaluation["splits"].items():
        # internal_test は件数と hash 以外を出さない。
        print(f"  {name}: {info}")
    if evaluation.get("audit_commitment"):
        print(f"  audit_commitment: {evaluation['audit_commitment']}")
    if not args.apply:
        print()
        print("--apply を付けると書き出す。eval_policy.py への pin は手で足すこと。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
