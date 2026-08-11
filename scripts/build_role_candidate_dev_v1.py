"""Build the held-out role candidate-dev v1 probe in quarantine.

The blueprint is fixed here before any rows are materialised.  It contains
seven role labels, five predicate roots per role, and two surface forms per
root.  This is a diagnostic candidate set, never a training source.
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
from kotowake.v2.dataset import V2Example, load_jsonl, validate_example
from kotowake.v2.verbalizer_baseline import render_trace_baseline_answer

SCHEMA_VERSION = "role-candidate-dev.v1"
CONTRACT = "jir-annotation-contract.v1+R6"
GENERATED_AT = "2026-08-11T00:00:00Z"
DEFAULT_OUTPUT = ROOT / "examples/quarantine/role_candidate_dev_v1.jsonl"

# These roots are fixed before sentence drafting.  They are deliberately
# compound sahen roots absent from the active training and public evaluation
# vocabularies; the audit below rejects any overlap rather than relying on
# this comment.
ROLE_ROOTS: dict[str, tuple[str, ...]] = {
    "主体": ("風洞検査", "工程監視", "設備巡回", "規格監査", "端末認証"),
    "対象": ("微粒子封緘", "衛星照合", "資材払出", "帳票保全", "装置校正"),
    "相手": ("試料寄託", "文書回覧", "情報転送", "荷役集約", "報告送達"),
    "場所": ("区画監視", "現場待機", "検査棟作業", "作業区画記録", "現場巡回"),
    "方向": ("車両転進", "資材回航", "試料移送", "部品転送", "装置移設"),
    "時点": ("時刻記録", "計測開始", "監査着手", "作業終結", "点検記録"),
    "目的": ("訓練参加", "研究出席", "安全講習参加", "審査同席", "整備支援"),
}

ROLE_VALUES = {
    "主体": "監査員",
    "対象": "部材",
    "相手": "連絡先",
    "場所": "作業区画",
    "方向": "新棟",
    "時点": "夕刻",
    "目的": "訓練",
}


def _candidate_id(case_id: str, text: str, target_jir: str) -> str:
    payload = "\n".join((SCHEMA_VERSION, case_id, normalize_text(text), target_jir))
    return "cand-roledev-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _target_jir(predicate: str, actor: str, role: str, value: str, *, passive: bool = False) -> str:
    if passive:
        atom = f"{predicate}(主体={actor}, 対象={value})"
    else:
        atom = f"{predicate}(主体={actor}, {role}={value})"
    return f"事実 F1: {atom} = 真\n質問 Q2: {atom} = ?"


def _case(role: str, predicate: str, index: int, surface: str) -> dict[str, Any]:
    suffix = f"RD{index:03d}"
    actor = f"作業員{suffix}"
    value = f"{ROLE_VALUES[role]}{suffix}"
    verb = predicate + ("された" if role == "主体" and surface == "passive" else "した")
    if role == "主体":
        patient = f"装置{suffix}"
        if surface == "passive":
            text = f"{actor}に{patient}が{verb}。{actor}に{patient}が{verb}か。"
        else:
            text = f"{actor}が{patient}を{verb}。{actor}が{patient}を{verb}か。"
        target = _target_jir(
            predicate,
            actor,
            "対象",
            patient,
            passive=surface == "passive",
        )
    else:
        text = (
            f"{actor}が{value}に{verb}。{actor}が{value}に{verb}か。"
            if surface == "active"
            else f"{actor}は{value}に{verb}。{actor}は{value}に{verb}か。"
        )
        target = _target_jir(predicate, actor, role, value)
    return {
        "case_id": f"roledev-v1-{role}-{index:03d}",
        "input": text,
        "target_jir": target,
        "role": role,
        "predicate_root": predicate,
        "surface_type": surface,
        "control": False,
    }


def _controls() -> list[dict[str, Any]]:
    return [
        {
            "case_id": "roledev-v1-control-seat-001",
            "input": "係員RD901が席RD901にいる。係員RD901が席RD901にいるか。",
            "target_jir": "事実 F1: 居る(主体=係員RD901, 場所=席RD901) = 真\n質問 Q2: 居る(主体=係員RD901, 場所=席RD901) = ?",
            "role": "場所",
            "predicate_root": "いる",
            "surface_type": "stative_control",
            "control": True,
        },
        {
            "case_id": "roledev-v1-control-transfer-001",
            "input": "係員RD902が担当者RD902に資料RD902を渡した。係員RD902が担当者RD902に資料RD902を渡したか。",
            "target_jir": "事実 F1: 渡す(主体=係員RD902, 相手=担当者RD902, 対象=資料RD902) = 真\n質問 Q2: 渡す(主体=係員RD902, 相手=担当者RD902, 対象=資料RD902) = ?",
            "role": "相手",
            "predicate_root": "渡す",
            "surface_type": "recipient_control",
            "control": True,
        },
    ]


def blueprint() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    index = 1
    for role, roots in ROLE_ROOTS.items():
        for predicate in roots:
            surfaces = ("passive", "active") if role == "主体" else ("active", "topic")
            for surface in surfaces:
                rows.append(_case(role, predicate, index, surface))
                index += 1
    rows.extend(_controls())
    return rows


def _metadata(case: dict[str, Any], family: str) -> dict[str, Any]:
    candidate_id = _candidate_id(case["case_id"], case["input"], case["target_jir"])
    return {
        "annotation_contract": CONTRACT,
        "schema_version": SCHEMA_VERSION,
        "candidate_id": candidate_id,
        "source_example_id": case["case_id"],
        "root_example_id": case["case_id"],
        "ast_family_id": family,
        "source_dataset": SCHEMA_VERSION,
        "source_split": "quarantine",
        "persona": "fixed_role_blueprint_v1",
        "generator_model": "hand-authored-spec-v1",
        "judge_model": "",
        "generator_prompt_version": "none",
        "judge_prompt_version": "pending-independent-review",
        "candidate_index": 0,
        "judge_verdict": "UNREVIEWED",
        "judge_confidence": 0.0,
        "judge_reason": "Independent mechanical review is required before promotion.",
        "mechanical_checks": {
            "single_line": True,
            "non_empty": True,
            "differs_from_original": True,
            "parse_validate_logic": True,
            "role_probe": case["role"],
            "predicate_root": case["predicate_root"],
            "surface_type": case["surface_type"],
            "control": bool(case["control"]),
        },
        "review_status": "pending",
        "review_method": "",
        "review_notes": "Quarantine-only held-out role probe; never train on this artifact.",
        "corpus_tier": "quarantine",
        "generated_at": GENERATED_AT,
    }


def build_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in blueprint():
        family = ast_family_id(case["target_jir"])
        if not family:
            raise ValueError(f"cannot compute ast_family_id: {case['case_id']}")
        example = V2Example.from_jir(
            example_id=case["case_id"],
            input=case["input"],
            target_jir=case["target_jir"],
            answer="役割候補の独立レビュー待ちです。",
            metadata=_metadata(case, family),
        )
        issues = validate_example(example)
        if issues:
            raise ValueError(f"invalid row {case['case_id']}: {issues}")
        rows.append(example.to_jsonable())
    if len(rows) != 72:
        raise AssertionError(f"expected 70 role rows + 2 controls, got {len(rows)}")
    return rows


def _predicate_set(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    values: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        target = str(row.get("target_jir", row.get("gold_jir", "")))
        if target:
            try:
                ast = V2Example.from_jir(
                    example_id=str(row.get("id", "audit")),
                    input=str(row.get("input", row.get("original", ""))),
                    target_jir=target,
                ).target_ast
            except Exception:
                continue
            for fact in ast.facts:
                values.add(fact.literal.atom.predicate)
            for rule in ast.rules:
                values.update(c.atom.predicate for c in rule.conditions)
                values.add(rule.conclusion.atom.predicate)
            values.update(q.atom.predicate for q in ast.queries)
    return values


def audit_quarantine(rows: list[dict[str, Any]]) -> None:
    heldout = [
        ROOT / "examples/v2_corpus_train_v7_rolecov.jsonl",
        ROOT / "examples/v2_dev_v4.jsonl",
        ROOT / "examples/evaluation_v2/20260806-v4/calibration.v2.jsonl",
        ROOT / "examples/evaluation_v2/20260806-v4/internal_test.candidates.jsonl",
        ROOT / "examples/v2_eval_phaseA.jsonl",
        ROOT / "examples/blind_v2/kotowake-blind-v2-20260801-v3.public.jsonl",
    ]
    input_ids: set[str] = set()
    family_ids: set[str] = set()
    predicates: set[str] = set()
    for path in heldout:
        if not path.is_file():
            continue
        for raw in path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            text = str(row.get("input", row.get("original", row.get("paraphrase", ""))))
            if text:
                input_ids.add(normalize_text(text))
            target = str(row.get("target_jir", row.get("gold_jir", "")))
            if target:
                try:
                    family_ids.add(ast_family_id(target))
                except Exception:
                    pass
        predicates.update(_predicate_set(path))
    seen_ids: set[str] = set()
    seen_roots: set[str] = set()
    seen_families: set[str] = set()
    seen_inputs: set[str] = set()
    seen_predicates: set[str] = set()
    for row in rows:
        row_id = str(row.get("id", ""))
        metadata = dict(row.get("metadata") or {})
        family = str(metadata.get("ast_family_id", ""))
        root = str(metadata.get("root_example_id", ""))
        normalized = normalize_text(str(row.get("input", "")))
        predicate = str(metadata.get("mechanical_checks", {}).get("predicate_root", ""))
        if row_id in seen_ids or root in seen_roots or family in seen_families or normalized in seen_inputs:
            raise ValueError(f"duplicate identity in role candidate-dev: {row_id}")
        control = bool(metadata.get("mechanical_checks", {}).get("control"))
        if normalized in input_ids or family in family_ids or (not control and predicate in predicates):
            raise ValueError(f"held-out overlap for role candidate-dev: {row_id}")
        seen_ids.add(row_id)
        seen_roots.add(root)
        seen_families.add(family)
        seen_inputs.add(normalized)
        seen_predicates.add(predicate)
        if metadata.get("corpus_tier") != "quarantine" or metadata.get("review_status") != "pending":
            raise ValueError(f"row is not pending quarantine: {row_id}")
    role_counts = {role: 0 for role in ROLE_ROOTS}
    for row in rows:
        role = str(row["metadata"]["mechanical_checks"]["role_probe"])
        if role in role_counts and not row["metadata"]["mechanical_checks"]["control"]:
            role_counts[role] += 1
    if role_counts != {role: 10 for role in ROLE_ROOTS}:
        raise ValueError(f"role balance mismatch: {role_counts}")


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = build_rows()
    audit_quarantine(rows)
    print("role rows: 70")
    print("controls: 2")
    print("roles: " + ", ".join(ROLE_ROOTS))
    print("tier: quarantine (all rows)")
    print("review: pending (all rows)")
    if args.write:
        write_rows(rows, args.output)
        print(f"wrote: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
