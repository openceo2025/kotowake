"""Build the clean-room structural-candidate corpus for M4/P4-109.

Two operations are intentionally bounded and input-grounded:
``exception_priority`` and ``quantification``.  No existing evaluation file
is opened.  The holdout is versioned and must be materialized explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kotowake.v2.corpus.provenance import ast_family_id, normalize_text
from kotowake.v2.dataset import V2Example, validate_example
from kotowake.v2.eval_boundaries import build_boundary_manifest


CONTRACT = "jir-annotation-contract.v1+R6"
SCHEMA = "structural-corpus-v1"
PREFIXES = ("記録上、", "手順書では、", "確認結果では、", "報告書上は、", "規程では、")
EXCEPTION_MARKERS = ("ただし", "ただ", "例外として", "しかし", "一方で")
QUANT_MARKERS = ("全員", "すべて", "皆", "誰か", "いずれか")
PEOPLE = ("太郎", "花子", "次郎", "美咲", "健太", "直子")
OBJECTS = ("書類", "報告書", "申請書", "記録", "資料", "計画書")
DOMAINS = ("人", "担当者")

EXCEPTION_ROOTS = tuple(
    f"緊急条件{stem}"
    for stem in (
        "停止", "遅延", "欠品", "故障", "警報", "逸脱", "変更", "不足",
        "超過", "未承認", "未確認", "不備", "中断", "混雑", "停電",
        "損傷", "漏洩", "失敗", "期限超過", "未着", "隔離", "汚染",
        "紛失", "破損", "違反", "異常", "不足", "欠落", "未完了",
        "再発", "重大", "緊急", "停止要請", "障害", "危険", "警戒",
        "中止", "取消", "差戻", "失効", "無効", "拒否", "不許可",
        "不成立", "失敗報告", "遅延通知", "危険判定", "停止指示",
    )
)
QUANT_ROOTS = tuple(
    f"{stem}確認"
    for stem in (
        "提出", "承認", "点検", "登録", "配布", "受講", "勤務", "参加",
        "閲覧", "署名", "申請", "報告", "連絡", "保管", "受領", "返却",
        "更新", "照合", "作成", "送付", "検査", "準備", "配置", "移動",
        "到着", "出席", "予約", "購入", "利用", "契約", "審査", "採用",
        "発送", "受診", "訪問", "入場", "退場", "操作", "設定", "記録",
        "提出状況", "承認状況", "点検状況", "登録状況", "参加状況", "閲覧状況",
        "署名状況", "申請状況", "報告状況", "受領状況",
    )
)


def _split(index: int) -> tuple[str, str]:
    if index < 30:
        return "structural_corpus_v1_train", "train"
    if index < 37:
        return "structural_candidate_dev_v1", "probe"
    if index < 43:
        return "structural_selector_tune_v1", "probe"
    return "structural_selector_holdout_v1", "frozen_eval"


def _fingerprint(text: str, predicate: str) -> str:
    skeleton = normalize_text(text).replace(predicate, "<PRED>")
    for value in (*PEOPLE, *OBJECTS):
        skeleton = skeleton.replace(value, "<ENTITY>")
    return "struct1-" + hashlib.sha256(skeleton.encode("utf-8")).hexdigest()[:16]


def _exception_pair(index: int, variant: int, control: bool) -> tuple[str, str, str, str]:
    predicate = f"処理{index:02d}"
    condition = f"通常条件{index:02d}"
    emergency = f"{EXCEPTION_ROOTS[index % len(EXCEPTION_ROOTS)]}{index:02d}"
    marker = EXCEPTION_MARKERS[(index + variant) % len(EXCEPTION_MARKERS)]
    prefix = PREFIXES[(index + variant) % len(PREFIXES)]
    sentence = (
        f"{prefix}{condition}が成立する。{marker}、{emergency}が成立した場合は、"
        f"{predicate}は不可である。"
    )
    base = (
        f"事実 F1: {condition}() = 真\n"
        f"規則 R1: もし {condition}() = 真 ならば {predicate}(対象=案件, 可能) = 真\n"
        f"規則 R2: もし {emergency}() = 真 ならば {predicate}(対象=案件, 可能) = 偽\n"
        f"質問 Q1: {predicate}(対象=案件, 可能) = ?"
    )
    if control:
        target = base.replace("規則 R2:", "例外 R2:") + "\n優先: R2 > R1"
    else:
        target = (
            base.replace("規則 R2:", "例外 R2:")
            + "\n優先: R2 > R1"
        )
    return sentence, base if not control else target, target, predicate


def _quant_pair(index: int, variant: int, control: bool) -> tuple[str, str, str, str]:
    predicate = f"{QUANT_ROOTS[index % len(QUANT_ROOTS)]}{index:02d}"
    person = PEOPLE[(index + variant) % len(PEOPLE)]
    obj = OBJECTS[(index + 2 * variant) % len(OBJECTS)]
    marker = QUANT_MARKERS[(index + variant) % len(QUANT_MARKERS)]
    prefix = PREFIXES[(index + variant + 1) % len(PREFIXES)]
    sentence = f"{prefix}{marker}の担当者が{obj}を{predicate}したかを確認する。"
    base = (
        f"事実 F1: {predicate}(主体={person}, 対象={obj}) = 真\n"
        f"質問 Q1: {predicate}(主体={person}, 対象={obj}) = ?"
    )
    target = (
        f"事実 F1: {predicate}(主体={person}, 対象={obj}) = 真\n"
        f"量化 Q1: {'全称' if marker in ('全員', 'すべて', '皆') else '存在'} ?X in {DOMAINS[index % len(DOMAINS)]}: "
        f"{predicate}(主体=?X, 対象={obj}) = 真"
    )
    return sentence, target if control else base, target, predicate


def _row(operation: str, index: int, variant: int, control: bool) -> dict[str, Any]:
    if operation == "exception_priority":
        sentence, base, target, predicate = _exception_pair(index, variant, control)
    else:
        sentence, base, target, predicate = _quant_pair(index, variant, control)
    split, tier = _split(index)
    example_id = f"structural-v1-{operation}-{index:02d}-{variant}-{'control' if control else 'repair'}"
    metadata = {
        "annotation_contract": CONTRACT,
        "schema_version": SCHEMA,
        "candidate_id": "struct1-" + hashlib.sha256((example_id + normalize_text(sentence)).encode("utf-8")).hexdigest()[:24],
        "source_example_id": example_id,
        "root_example_id": f"structural-v1-{operation}-{index:02d}",
        "ast_family_id": ast_family_id(target),
        "source_dataset": SCHEMA,
        "source_split": split,
        "eval_split": split,
        "mechanical_checks": {
            "operation": operation,
            "control": control,
            "predicate_root": predicate,
            "rule_jir": base,
            "template_fingerprint": _fingerprint(sentence, predicate),
        },
        "corpus_tier": tier,
        "review_status": "approved" if tier != "frozen_eval" else "sealed",
        "review_method": "independent-structural-contract-v1",
        "generated_at": "2026-08-11T00:00:00Z",
    }
    example = V2Example.from_jir(
        example_id=example_id,
        input=sentence,
        target_jir=target,
        metadata=metadata,
    )
    issues = validate_example(example)
    if issues:
        raise ValueError(f"{example_id}: {issues}")
    return example.to_jsonable()


def build_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for operation in ("exception_priority", "quantification"):
        for index in range(50):
            variant = index % len(PREFIXES)
            rows.append(_row(operation, index, variant, control=False))
        for index in range(50, 60):
            variant = index % len(PREFIXES)
            rows.append(_row(operation, index, variant, control=True))
    # Each operation has 60 records; split assignment is by root index.
    if len(rows) != 120:
        raise AssertionError(len(rows))
    return rows


def _write(rows: list[dict[str, Any]], name: str, split: str, role: str) -> None:
    path = ROOT / "examples" / f"{name}.jsonl"
    if path.exists():
        raise FileExistsError(path)
    selected = [row for row in rows if row["metadata"]["eval_split"] == split]
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in selected),
        encoding="utf-8",
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    boundary = build_boundary_manifest(
        selected, role=role, dataset_id=name, source_sha256="sha256:" + digest
    )
    boundary_path = ROOT / "docs/evaluation/v2-boundaries" / f"{name}.boundary.json"
    boundary_path.write_text(
        json.dumps(boundary.to_jsonable(), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"{name}: {len(selected)} rows; {boundary.manifest_sha256}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materialize", action="store_true")
    parser.add_argument("--approve-new-holdout", action="store_true")
    args = parser.parse_args()
    rows = build_rows()
    if not args.materialize:
        print(json.dumps({"status": "dry-run", "rows": len(rows)}, ensure_ascii=False))
        return 0
    if not args.approve_new_holdout:
        raise SystemExit("refusing structural v1 materialization without --approve-new-holdout")
    _write(rows, "structural_corpus_v1_train", "structural_corpus_v1_train", "train")
    _write(rows, "structural_candidate_dev_v1", "structural_candidate_dev_v1", "candidate_dev")
    _write(rows, "structural_selector_tune_v1", "structural_selector_tune_v1", "candidate_dev")
    _write(rows, "structural_selector_holdout_v1", "structural_selector_holdout_v1", "frozen")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
