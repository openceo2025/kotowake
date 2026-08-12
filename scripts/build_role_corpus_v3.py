"""Build the clean-room P4-106 role corpus v3.

The generator has no path or loader for protected evaluation artifacts.  Roots
are assigned to splits before rows are drafted; all overlap checks are local to
this new artifact and rely on stable identifiers recomputed from the rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kotowake.v2.corpus.provenance import ast_family_id, normalize_text
from kotowake.v2.dataset import V2Example, validate_example
from kotowake.v2.verbalizer_baseline import render_trace_baseline_answer

SCHEMA = "role-corpus-v3"
CONTRACT = "jir-annotation-contract.v1+R6"
GENERATED_AT = "2026-08-11T00:00:00Z"
ROLES = ("主体", "対象", "相手", "場所", "方向", "時点", "目的")
DEFAULT_OUTPUT = ROOT / "examples/quarantine/role_corpus_v3_clean.jsonl"

ROOT_PARTS = {
    "主体": (("配管", "倉庫", "計器", "文書", "制御"), ("監理", "巡視", "点検", "照査", "確認", "記録", "測定")),
    "対象": (("試料", "部材", "帳票", "装置", "資材"), ("封緘", "照合", "払出", "保全", "校正", "検量", "整理")),
    "相手": (("連絡", "受付", "顧客", "窓口", "担当"), ("回覧", "転送", "送達", "照会", "通知", "連絡", "応対")),
    "場所": (("作業", "保管", "検査", "研究", "搬送"), ("区画", "区域", "棟内", "現場", "室内", "構内", "地点")),
    "方向": (("車両", "資材", "試料", "部品", "装置"), ("転進", "回航", "移送", "転送", "移設", "搬入", "搬出")),
    "時点": (("時刻", "計測", "監査", "作業", "点検"), ("記録", "開始", "着手", "終結", "実施", "完了", "確定")),
    "目的": (("訓練", "研究", "安全", "審査", "整備"), ("参加", "出席", "講習", "同席", "支援", "実施", "対応")),
}
ACTORS = ("作業員", "担当者", "監査員", "整備員", "検査員", "記録員")
ENTITY_HEADS = ("資材", "帳票", "設備", "人物", "区画", "夕方", "訓練")
ADVERBS = ("", "確実に", "正式に", "予定どおり")
ENDINGS = ("した", "しました", "実施した")
QUESTION_ENDINGS = ("か。", "のか。", "でしょうか。")


def _roots(role: str) -> tuple[str, ...]:
    left, right = ROOT_PARTS[role]
    return tuple("R3" + a + b for a in left for b in right)


def _split(root_index: int) -> str:
    if root_index < 20:
        return "role_corpus_v3_train"
    if root_index < 25:
        return "role_corpus_v3_candidate_dev"
    if root_index < 30:
        return "selector_tune_v2"
    return "selector_holdout_v2"


def _target(predicate: str, actor: str, role: str, value: str, patient: str = "") -> str:
    args = [f"主体={actor}"]
    if patient:
        args.append(f"対象={patient}")
    if role != "主体":
        args.append(f"{role}={value}")
    atom = f"{predicate}({', '.join(args)})"
    return f"事実 F1: {atom} = 真\n質問 Q2: {atom} = ?"


def _surface(index: int, variant: int, actor: str, value: str, predicate: str, role: str) -> tuple[str, str]:
    code = (index * 2 + variant) % 24
    adverb = ADVERBS[code % len(ADVERBS)]
    ending = ENDINGS[(code // len(ADVERBS)) % len(ENDINGS)]
    question = QUESTION_ENDINGS[(code // (len(ADVERBS) * len(ENDINGS))) % len(QUESTION_ENDINGS)]
    topic = code % 2 == 1
    subject = "は" if topic else "が"
    patient = f"{ENTITY_HEADS[(index + variant) % len(ENTITY_HEADS)]}R3{index:03d}{variant}"
    if role == "主体":
        if code % 6 == 0:
            text = f"{patient}が{actor}に{adverb}{predicate}された。{patient}が{actor}に{adverb}{predicate}されたか。"
            return text, "passive"
        text = f"{actor}{subject}{patient}を{adverb}{predicate}{ending}。{actor}{subject}{patient}を{adverb}{predicate}{ending}{question}"
        return text, "active_topic"
    text = f"{actor}{subject}{value}に{adverb}{predicate}{ending}。{actor}{subject}{value}に{adverb}{predicate}{ending}{question}"
    return text, "active_topic"


def _template_fingerprint(text: str, predicate: str) -> str:
    skeleton = normalize_text(text)
    skeleton = skeleton.replace(predicate, "<PRED>")
    skeleton = re.sub(r"R3\d{4}", "<ENT>", skeleton)
    skeleton = re.sub(r"R3\d{3}[01]", "<ENT>", skeleton)
    return "tpl3-" + hashlib.sha256(skeleton.encode("utf-8")).hexdigest()[:16]


def _case(role: str, predicate: str, root_index: int, variant: int, ordinal: int) -> dict[str, Any]:
    suffix = f"R3{ordinal:04d}"
    actor = f"{ACTORS[ordinal % len(ACTORS)]}{suffix}"
    value = f"{ENTITY_HEADS[(ordinal + 2) % len(ENTITY_HEADS)]}{suffix}"
    text, surface_type = _surface(root_index, variant, actor, value, predicate, role)
    patient = f"{ENTITY_HEADS[(root_index + variant) % len(ENTITY_HEADS)]}R3{root_index:03d}{variant}"
    target = _target(predicate, actor, role, value, patient if role == "主体" else "")
    return {
        "id": f"role-corpus-v3-{role}-{root_index:02d}-{variant}",
        "input": text,
        "target_jir": target,
        "role": role,
        "predicate_root": predicate,
        "root_index": root_index,
        "surface_type": surface_type,
        "split": _split(root_index),
        "template_fingerprint": _template_fingerprint(text, predicate),
    }


def _candidate_id(case: dict[str, Any], family: str) -> str:
    payload = "\n".join((SCHEMA, case["id"], normalize_text(case["input"]), family))
    return "role3-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _baseline_jir(target_jir: str, role: str) -> str:
    """Create the deterministic rule-layer baseline for the role probe.

    The probe measures selection among typed candidates, so the baseline is
    intentionally stored as a derived input-layer output.  It never changes
    truth, predicates, statement count, or values.
    """
    if role in {"主体", "相手"}:
        return target_jir
    return target_jir.replace(f"{role}=", "相手=", 1)


def build_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ordinal = 0
    for role in ROLES:
        roots = _roots(role)
        if len(roots) != 35:
            raise AssertionError(f"{role}: expected 35 roots")
        for root_index, predicate in enumerate(roots):
            for variant in (0, 1):
                case = _case(role, predicate, root_index, variant, ordinal)
                family = ast_family_id(case["target_jir"])
                metadata = {
                    "annotation_contract": CONTRACT,
                    "schema_version": SCHEMA,
                    "candidate_id": _candidate_id(case, family),
                    "source_example_id": case["id"],
                    "root_example_id": f"role-corpus-v3-{role}-{root_index:02d}",
                    "ast_family_id": family,
                    "source_dataset": SCHEMA,
                    "source_split": case["split"],
                    "eval_split": case["split"],
                    "persona": "role_coverage_blueprint_v3",
                    "generator_model": "hand-authored-spec-v3",
                    "judge_model": "mechanical-surface-review-v3",
                    "generator_prompt_version": "none",
                    "judge_prompt_version": "surface-contract-v3",
                    "candidate_index": 0,
                    "judge_verdict": "UNREVIEWED",
                    "judge_confidence": 0.0,
                    "judge_reason": "Pending independent surface-contract review.",
                    "mechanical_checks": {
                        "role": role,
                        "predicate_root": predicate,
                        "surface_type": case["surface_type"],
                        "template_fingerprint": case["template_fingerprint"],
                        "root_index": root_index,
                        "variant": variant,
                        "rule_jir": _baseline_jir(case["target_jir"], role),
                    },
                    "review_status": "pending",
                    "review_method": "",
                    "review_notes": "P4-106 v3 clean-room quarantine.",
                    "corpus_tier": "quarantine",
                    "generated_at": GENERATED_AT,
                }
                example = V2Example.from_jir(
                    example_id=case["id"],
                    input=case["input"],
                    target_jir=case["target_jir"],
                    answer="役割候補の独立レビュー待ちです。",
                    metadata=metadata,
                )
                issues = validate_example(example)
                if issues:
                    raise ValueError(f"invalid {case['id']}: {issues}")
                rows.append(example.to_jsonable())
                ordinal += 1
    if len(rows) != 490:
        raise AssertionError(f"expected 490 rows, got {len(rows)}")
    return rows


def audit_rows(rows: list[dict[str, Any]]) -> None:
    ids: set[str] = set()
    roots: dict[str, str] = {}
    families: set[str] = set()
    inputs: set[str] = set()
    for row in rows:
        metadata = row["metadata"]
        row_id = str(row["id"])
        root = str(metadata["root_example_id"])
        family = str(metadata["ast_family_id"])
        text = normalize_text(str(row["input"]))
        split = str(metadata["eval_split"])
        if row_id in ids or family in families or text in inputs:
            raise ValueError(f"duplicate identity: {row_id}")
        if root in roots and roots[root] != split:
            raise ValueError(f"root split leakage: {row_id}")
        if metadata.get("corpus_tier") != "quarantine" or metadata.get("review_status") != "pending":
            raise ValueError(f"not quarantine: {row_id}")
        ids.add(row_id); roots[root] = split; families.add(family); inputs.add(text)


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = build_rows(); audit_rows(rows)
    print(f"rows: {len(rows)}; roots: 245; protected-artifact reads: 0")
    if args.write:
        write_rows(rows, args.output)
        print(f"wrote: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
