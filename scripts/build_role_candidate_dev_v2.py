"""Build a clean-room role candidate probe.

This builder is deliberately self-contained.  It does not inspect any
training, calibration, internal, frozen, or blind artifact.  The resulting
rows remain quarantine until the separate reviewer promotes them.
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
from kotowake.v2.verbalizer_baseline import render_trace_baseline_answer

SCHEMA_VERSION = "role-candidate-dev.v2"
CONTRACT = "jir-annotation-contract.v1+R6"
GENERATED_AT = "2026-08-11T00:00:00Z"
DEFAULT_OUTPUT = ROOT / "examples/quarantine/role_candidate_dev_v2.jsonl"

ROLE_ROOTS: dict[str, tuple[str, ...]] = {
    "主体": ("風洞検査", "工程監視", "設備巡回", "規格監査", "端末認証"),
    "対象": ("微粒子封緘", "衛星照合", "資材払出", "帳票保全", "装置校正"),
    "相手": ("試料寄託", "文書回覧", "情報転送", "荷役集約", "報告送達"),
    "場所": ("区画監視", "現場待機", "検査棟作業", "作業区画記録", "現場巡回"),
    "方向": ("車両転進", "資材回航", "試料移送", "部品転送", "装置移設"),
    "時点": ("時刻記録", "計測開始", "監査着手", "作業終結", "点検記録"),
    "目的": ("訓練参加", "研究出席", "安全講習参加", "審査同席", "整備支援"),
}

ROLE_VALUES = ("資材", "帳票", "設備", "人物", "区画", "夕方", "訓練")


def _candidate_id(case_id: str, text: str, target_jir: str) -> str:
    payload = "\n".join((SCHEMA_VERSION, case_id, normalize_text(text), target_jir))
    return "cand-roledev2-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _target_jir(predicate: str, actor: str, role: str, value: str, *, passive: bool = False) -> str:
    if passive or role == "主体":
        atom = f"{predicate}(主体={actor}, 対象={value})"
    else:
        atom = f"{predicate}(主体={actor}, {role}={value})"
    return f"事実 F1: {atom} = 真\n質問 Q2: {atom} = ?"


def _case(role: str, predicate: str, index: int, surface: str) -> dict[str, Any]:
    suffix = f"R2D{index:03d}"
    actor = f"担当者{suffix}"
    value = f"{ROLE_VALUES[index % len(ROLE_VALUES)]}{suffix}"
    if role == "主体" and surface == "passive":
        patient = f"装置{suffix}"
        text = f"{actor}に{patient}が{predicate}された。{actor}に{patient}が{predicate}されたか。"
        target = _target_jir(predicate, actor, role, patient, passive=True)
    elif role == "主体":
        patient = f"装置{suffix}"
        text = f"{actor}が{patient}を{predicate}した。{actor}が{patient}を{predicate}したか。"
        target = _target_jir(predicate, actor, role, patient)
    elif surface == "active":
        text = f"{actor}が{value}に{predicate}した。{actor}が{value}に{predicate}したか。"
        target = _target_jir(predicate, actor, role, value)
    else:
        text = f"{actor}は{value}に{predicate}した。{actor}は{value}に{predicate}したか。"
        target = _target_jir(predicate, actor, role, value)
    return {
        "case_id": f"roledev-v2-{role}-{index:03d}",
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
            "case_id": "roledev-v2-control-seat-001",
            "input": "係員R2D901が席R2D901にいる。係員R2D901が席R2D901にいるか。",
            "target_jir": "事実 F1: 居る(主体=係員R2D901, 場所=席R2D901) = 真\n質問 Q2: 居る(主体=係員R2D901, 場所=席R2D901) = ?",
            "role": "場所",
            "predicate_root": "居る",
            "surface_type": "stative_control",
            "control": True,
        },
        {
            "case_id": "roledev-v2-control-transfer-001",
            "input": "係員R2D902が担当者R2D902に資料R2D902を渡した。係員R2D902が担当者R2D902に資料R2D902を渡したか。",
            "target_jir": "事実 F1: 渡す(主体=係員R2D902, 相手=担当者R2D902, 対象=資料R2D902) = 真\n質問 Q2: 渡す(主体=係員R2D902, 相手=担当者R2D902, 対象=資料R2D902) = ?",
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
        "persona": "fixed_role_blueprint_v2",
        "generator_model": "hand-authored-spec-v2",
        "judge_model": "",
        "generator_prompt_version": "none",
        "judge_prompt_version": "pending-independent-review",
        "candidate_index": 0,
        "judge_verdict": "UNREVIEWED",
        "judge_confidence": 0.0,
        "judge_reason": "Independent surface-contract review is required.",
        "mechanical_checks": {
            "single_line": True,
            "non_empty": True,
            "differs_from_original": True,
            "role_probe": case["role"],
            "predicate_root": case["predicate_root"],
            "surface_type": case["surface_type"],
            "control": bool(case["control"]),
        },
        "review_status": "pending",
        "review_method": "",
        "review_notes": "Quarantine-only clean-room probe.",
        "corpus_tier": "quarantine",
        "generated_at": GENERATED_AT,
    }


def build_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in blueprint():
        family = ast_family_id(case["target_jir"])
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
        raise AssertionError(f"expected 72 rows, got {len(rows)}")
    return rows


def audit_quarantine(rows: list[dict[str, Any]]) -> None:
    ids: set[str] = set()
    families: set[str] = set()
    inputs: set[str] = set()
    roles = {role: 0 for role in ROLE_ROOTS}
    for row in rows:
        metadata = dict(row["metadata"])
        row_id = str(row["id"])
        family = str(metadata["ast_family_id"])
        text = normalize_text(str(row["input"]))
        if row_id in ids or family in families or text in inputs:
            raise ValueError(f"duplicate identity: {row_id}")
        if metadata.get("corpus_tier") != "quarantine" or metadata.get("review_status") != "pending":
            raise ValueError(f"row is not pending quarantine: {row_id}")
        role = str(metadata["mechanical_checks"]["role_probe"])
        if not metadata["mechanical_checks"]["control"]:
            roles[role] += 1
        ids.add(row_id)
        families.add(family)
        inputs.add(text)
    if roles != {role: 10 for role in ROLE_ROOTS}:
        raise ValueError(f"role balance mismatch: {roles}")


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = build_rows()
    audit_quarantine(rows)
    print(f"rows: {len(rows)}; protected-artifact reads: 0")
    if args.write:
        write_rows(rows, args.output)
        print(f"wrote: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
