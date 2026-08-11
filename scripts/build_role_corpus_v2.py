"""Build the P4-106 role-coverage corpus in quarantine.

The split is assigned to a predicate root before any row is materialised.  The
artifact is deliberately separate from the active train corpus; promotion is
performed by ``promote_role_corpus_v2.py`` after an independent mechanical
review.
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

SCHEMA = "role-corpus-v2"
CONTRACT = "jir-annotation-contract.v1+R6"
GENERATED_AT = "2026-08-11T00:00:00Z"
DEFAULT_OUTPUT = ROOT / "examples/quarantine/role_corpus_v2.jsonl"

ROLES = ("主体", "対象", "相手", "場所", "方向", "時点", "目的")
ROOT_PARTS = {
    "主体": (("配管", "倉庫", "計器", "文書", "制御"), ("監理", "巡視", "点検", "照査", "確認", "記録", "測定")),
    "対象": (("試料", "部材", "帳票", "装置", "資材"), ("封緘", "照合", "払出", "保全", "校正", "検量", "整理")),
    "相手": (("連絡", "受付", "顧客", "窓口", "担当"), ("回覧", "転送", "送達", "照会", "通知", "連絡", "応対")),
    "場所": (("作業", "保管", "検査", "研究", "搬送"), ("区画", "区域", "棟内", "現場", "室内", "構内", "地点")),
    "方向": (("車両", "資材", "試料", "部品", "装置"), ("転進", "回航", "移送", "転送", "移設", "搬入", "搬出")),
    "時点": (("時刻", "計測", "監査", "作業", "点検"), ("記録", "開始", "着手", "終結", "実施", "完了", "確定")),
    "目的": (("訓練", "研究", "安全", "審査", "整備"), ("参加", "出席", "講習", "同席", "支援", "実施", "対応")),
}
ROLE_VALUES = {
    "主体": "監査担当", "対象": "検査対象", "相手": "連絡窓口",
    "場所": "作業区画", "方向": "新棟", "時点": "夕刻", "目的": "訓練",
}
ACTORS = ("作業員", "担当者", "監査員", "整備員", "検査員", "記録員")
PATIENTS = ("部材", "試料", "帳票", "装置", "資材", "設備")


def _roots(role: str) -> tuple[str, ...]:
    left, right = ROOT_PARTS[role]
    # A deterministic namespace prevents accidental predicate reuse with any
    # historical corpus while keeping the roots parseable as Japanese nouns.
    return tuple("R2" + a + b for a in left for b in right)


def _split(root_index: int) -> str:
    if root_index < 20:
        return "role_corpus_v2_train"
    if root_index < 25:
        return "candidate_dev_v2"
    if root_index < 30:
        return "selector_tune_v1"
    return "selector_holdout_v1"


def _target(predicate: str, actor: str, role: str, value: str, *, patient: str = "") -> str:
    args = [f"主体={actor}"]
    if patient:
        args.append(f"対象={patient}")
    if role != "主体":
        args.append(f"{role}={value}")
    atom = f"{predicate}({', '.join(args)})"
    return f"事実 F1: {atom} = 真\n質問 Q2: {atom} = ?"


def _case(role: str, predicate: str, root_index: int, surface: str, ordinal: int) -> dict[str, Any]:
    suffix = f"RC2{ordinal:03d}"
    actor = f"{ACTORS[ordinal % len(ACTORS)]}{suffix}"
    value = f"{ROLE_VALUES[role]}{suffix}"
    patient = f"{PATIENTS[ordinal % len(PATIENTS)]}{suffix}"
    if role == "主体" and surface == "passive":
        text = f"{patient}が{actor}に{predicate}された。{patient}が{actor}に{predicate}されたか。"
        target = _target(predicate, actor, role, value, patient=patient)
    elif role == "主体":
        text = f"{actor}が{patient}を{predicate}した。{actor}が{patient}を{predicate}したか。"
        target = _target(predicate, actor, role, value, patient=patient)
    elif surface == "active":
        text = f"{actor}が{value}に{predicate}した。{actor}が{value}に{predicate}したか。"
        target = _target(predicate, actor, role, value)
    else:
        text = f"{actor}は{value}に{predicate}した。{actor}は{value}に{predicate}したか。"
        target = _target(predicate, actor, role, value)
    case_id = f"role-corpus-v2-{role}-{root_index:02d}-{surface}"
    return {
        "id": case_id,
        "input": text,
        "target_jir": target,
        "role": role,
        "predicate_root": predicate,
        "root_index": root_index,
        "surface_type": surface,
        "split": _split(root_index),
        "template_id": f"{surface}-lexical-{ordinal % 24:02d}",
    }


def _candidate_id(case: dict[str, Any], family: str) -> str:
    payload = "\n".join((SCHEMA, case["id"], normalize_text(case["input"]), family))
    return "role2-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def build_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ordinal = 0
    for role in ROLES:
        roots = _roots(role)
        if len(roots) != 35:
            raise AssertionError(f"{role}: expected 35 roots, got {len(roots)}")
        for index, predicate in enumerate(roots):
            surfaces = ("passive", "active") if role == "主体" else ("active", "topic")
            for surface in surfaces:
                case = _case(role, predicate, index, surface, ordinal)
                family = ast_family_id(case["target_jir"])
                if not family:
                    raise ValueError(f"cannot compute ast family: {case['id']}")
                metadata = {
                    "annotation_contract": CONTRACT,
                    "schema_version": SCHEMA,
                    "candidate_id": _candidate_id(case, family),
                    "source_example_id": case["id"],
                    "root_example_id": f"role-corpus-v2-{role}-{index:02d}",
                    "ast_family_id": family,
                    "source_dataset": SCHEMA,
                    "source_split": case["split"],
                    "eval_split": case["split"],
                    "persona": "role_coverage_blueprint_v2",
                    "generator_model": "hand-authored-spec-v2",
                    "judge_model": "mechanical-review-v2",
                    "generator_prompt_version": "none",
                    "judge_prompt_version": "mechanical-role-v2",
                    "candidate_index": 0,
                    "judge_verdict": "UNREVIEWED",
                    "judge_confidence": 0.0,
                    "judge_reason": "Pending independent mechanical review.",
                    "mechanical_checks": {
                        "single_line": True,
                        "parse_validate_logic": True,
                        "role": role,
                        "predicate_root": predicate,
                        "surface_type": surface,
                        "template_id": case["template_id"],
                        "root_index": index,
                    },
                    "review_status": "pending",
                    "review_method": "",
                    "review_notes": "P4-106 quarantine; not trainable until review.",
                    "corpus_tier": "quarantine",
                    "generated_at": GENERATED_AT,
                }
                example = V2Example.from_jir(
                    example_id=case["id"], input=case["input"], target_jir=case["target_jir"],
                    answer="機械的な役割確認のための例です。", metadata=metadata,
                )
                issues = validate_example(example)
                if issues:
                    raise ValueError(f"invalid {case['id']}: {issues}")
                rows.append(example.to_jsonable())
                ordinal += 1
    if len(rows) != 490:
        raise AssertionError(f"expected 490 rows, got {len(rows)}")
    return rows


def _read_predicates(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    out: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        try:
            ast = V2Example.from_jsonable(row).target_ast
        except Exception:
            continue
        out.update(f.literal.atom.predicate for f in ast.facts)
        out.update(q.atom.predicate for q in ast.queries)
    return out


def audit(rows: list[dict[str, Any]]) -> None:
    existing = [
        ROOT / "examples/v2_corpus_train_v7_rolecov.jsonl",
        ROOT / "examples/v2_dev_v4.jsonl",
        ROOT / "examples/evaluation_v2/20260806-v4/calibration.v2.jsonl",
        ROOT / "examples/evaluation_v2/20260806-v4/internal_test.candidates.jsonl",
        ROOT / "examples/v2_eval_phaseA.jsonl",
        ROOT / "examples/blind_v2/kotowake-blind-v2-20260801-v3.public.jsonl",
        ROOT / "examples/role_candidate_dev_v1.jsonl",
    ]
    predicates = set().union(*(_read_predicates(path) for path in existing))
    ids: set[str] = set(); roots: dict[str, str] = {}; families: set[str] = set(); inputs: set[str] = set()
    for row in rows:
        meta = row["metadata"]; check = meta["mechanical_checks"]
        rid = str(row["id"]); root = str(meta["root_example_id"]); family = str(meta["ast_family_id"]); text = normalize_text(str(row["input"]))
        if rid in ids or family in families or text in inputs:
            raise ValueError(f"duplicate identity: {rid}")
        if check["predicate_root"] in predicates:
            raise ValueError(f"predicate overlap: {rid} {check['predicate_root']}")
        if meta["corpus_tier"] != "quarantine" or meta["review_status"] != "pending":
            raise ValueError(f"not quarantine: {rid}")
        if root in roots and roots[root] != meta["eval_split"]:
            raise ValueError(f"root split leakage: {rid}")
        ids.add(rid); roots[root] = meta["eval_split"]; families.add(family); inputs.add(text)
    per_role = {role: sum(row["metadata"]["mechanical_checks"]["role"] == role for row in rows) for role in ROLES}
    per_split = {split: sum(row["metadata"]["eval_split"] == split for row in rows) for split in ("role_corpus_v2_train", "candidate_dev_v2", "selector_tune_v1", "selector_holdout_v1")}
    if per_role != {role: 70 for role in ROLES} or per_split != {"role_corpus_v2_train": 280, "candidate_dev_v2": 70, "selector_tune_v1": 70, "selector_holdout_v1": 70}:
        raise ValueError(f"balance mismatch roles={per_role} splits={per_split}")
    # Root assignment is fixed before the two surface variants are emitted.
    for root, split in roots.items():
        if not split:
            raise ValueError(f"unassigned root {root}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = build_rows(); audit(rows)
    print("rows: 490 (7 roles x 35 roots x 2 surface forms)")
    print("split: train=280 candidate_dev=70 selector_tune=70 selector_holdout=70")
    print("status: quarantine / pending independent mechanical review")
    if args.write:
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
        print(f"wrote: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
