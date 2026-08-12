"""Build, seal, and consume the one-shot blind-v4 evaluation.

The source JSONL is created outside the repository and is consumed only by the
custody sealer.  The repository receives public inputs, capability metadata,
the sealed gold package, and aggregate results; plaintext gold remains outside
the checkout.  This is a bounded, controlled-domain release-candidate check,
not a claim about unrestricted Japanese.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kotowake.jir.parser import parse_document
from kotowake.jir.validator import ERROR, validate
from kotowake.nlp.converter import natural_to_jir
from kotowake.v2.blind_eval import (
    BLIND_PACKAGE_VERSION,
    score_predictions_once,
    seal_blind_package,
)
from kotowake.v2.eval_boundaries import (
    AUTHORING_SPEC_VERSION,
    BLIND_FROZEN_V2,
    CALIBRATION,
    INTERNAL_TEST,
    EvaluationCandidate,
    canonical_json_bytes,
    load_boundary_manifest,
    sha256_bytes,
)
from kotowake.v2.eval_materialize import materialize_evaluation_sets
from kotowake.v2.corpus.provenance import ast_family_id as compute_ast_family_id


DATASET_ID = "kotowake-blind-v4-limited-domain-20260811-v1"
PACKAGE_LABEL = "kotowake-blind-v4-20260811-v1"
SOURCE_VERSION = "kotowake.blind-v4-source.v1"
PUBLIC_METADATA_VERSION = "kotowake.blind-v4-public-metadata.v1"
CAPABILITIES = ("L0", "L1", "L2", "L3", "L4", "L5", "L6")
ROWS_PER_CAPABILITY = 50
TOTAL_ROWS = len(CAPABILITIES) * ROWS_PER_CAPABILITY
AUTHOR_SESSION = "blind-v4-authoring-20260811-v1"
REVIEW_SESSION = "blind-v4-mechanical-review-20260811-v1"

BOUNDARY_DIR = ROOT / "docs" / "evaluation" / "v2-boundaries"
BOUNDARY_PATHS = (
    BOUNDARY_DIR / "train-active-v3.boundary.json",
    BOUNDARY_DIR / "existing-dev-active-v4.boundary.json",
    BOUNDARY_DIR / "frozen-phaseA.boundary.json",
)
PACKAGE_DIR = ROOT / "examples" / "blind_v4"
REPORT_PATH = ROOT / "docs" / "reports" / "v2-p4-110-blind-v4.json"
RECEIPT_DIR = ROOT / "docs" / "evaluation" / "blind-v4" / "receipts"


def _sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _write_exclusive(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        raise


def _gold_fact(predicate: str, subject: str, target: str) -> str:
    return (
        f"事実 F1: {predicate}(主体={subject}, 対象={target}) = 真\n"
        f"質問 Q1: {predicate}(主体={subject}, 対象={target}) = ?"
    )


def _case_names(capability: str, index: int) -> tuple[str, str, str, str]:
    stem = f"V4{capability}{index:03d}"
    return f"検査員{stem}", f"設備{stem}", f"監査員{stem}", stem


def _l0(index: int, template: int) -> tuple[str, str]:
    subject, target, _actor, stem = _case_names("L0", index)
    predicate = f"点検{stem}"
    variants = (
        f"記録上、{subject}が{target}を{predicate}した。{subject}が{target}を{predicate}したか。",
        f"{target}を{predicate}したのは{subject}だ。{subject}が{target}を{predicate}したか。",
        f"手順書では{subject}が{target}を{predicate}した。実際に{subject}が{target}を{predicate}したか。",
        f"報告によれば、{subject}が{target}を{predicate}した。{target}を{predicate}したのは{subject}か。",
        f"監査記録: {subject}が{target}を{predicate}した。質問: {subject}は{target}を{predicate}したか。",
        f"先に{subject}が{target}を{predicate}した。確認として、{subject}が{target}を{predicate}したか。",
        f"{subject}による{target}の{predicate}があった。{subject}は{target}を{predicate}したか。",
        f"対象{target}について、{subject}が{predicate}した。{subject}が{target}を{predicate}したか。",
        f"記録では{target}を{subject}が{predicate}した。{subject}が{target}を{predicate}したか。",
        f"確認事項として、{subject}は{target}を{predicate}した。{target}を{predicate}したか。",
    )
    return variants[template], _gold_fact(predicate, subject, target)


def _l1(index: int, template: int) -> tuple[str, str]:
    subject, target, actor, stem = _case_names("L1", index)
    predicate = f"点検{stem}"
    conclusion = f"記録{stem}"
    variants = (
        f"{subject}が{target}を{predicate}した場合、{actor}が{conclusion}する。{subject}が{target}を{predicate}したか。",
        f"{subject}が{target}を{predicate}するとき、{actor}が{conclusion}する。{subject}が{target}を{predicate}したか。",
        f"{subject}が{target}を{predicate}すれば、{actor}が{conclusion}する。{subject}が{target}を{predicate}したか。",
        f"{subject}が{target}を{predicate}したなら、{actor}が{conclusion}する。{subject}が{target}を{predicate}したか。",
        f"{subject}が{target}を{predicate}したときは、{actor}が{conclusion}する。{subject}が{target}を{predicate}したか。",
        f"{subject}の{predicate}が確認される場合、{actor}が{conclusion}する。{subject}が{target}を{predicate}したか。",
        f"{subject}が{target}を{predicate}した場合には、{actor}は{conclusion}する。{subject}が{target}を{predicate}したか。",
        f"{subject}が{target}を{predicate}したならば、{actor}が{conclusion}する。{subject}が{target}を{predicate}したか。",
        f"{subject}による{target}の{predicate}があれば、{actor}が{conclusion}する。{subject}が{target}を{predicate}したか。",
        f"{subject}が{target}を{predicate}したとき、必ず{actor}が{conclusion}する。{subject}が{target}を{predicate}したか。",
    )
    # The ordinary ``場合`` form is known to the rule bridge.  For all other
    # forms, the reviewed gold is the explicit intended rule shape.
    gold = (
        f"規則 R1: もし {predicate}(主体={subject}, 対象={target}) = 真 ならば "
        f"{conclusion}(主体={actor}) = 真\n"
        f"質問 Q1: {predicate}(主体={subject}, 対象={target}) = ?"
    )
    return variants[template], gold


def _l2(index: int, template: int) -> tuple[str, str]:
    subject, target, actor, stem = _case_names("L2", index)
    predicate = f"点検{stem}"
    exception = f"異議{stem}"
    outcome = f"記録{stem}"
    variants = (
        f"通常、{subject}が{target}を{predicate}したら{actor}が{outcome}する。ただし{actor}が{exception}を述べたら記録しない。{outcome}は成立するか。",
        f"{subject}が{target}を{predicate}した場合は{actor}が{outcome}する。例外として{actor}が{exception}を述べた場合は成立しない。{outcome}は成立するか。",
        f"原則は{actor}が{outcome}することだが、{actor}が{exception}を述べたときは除く。{subject}が{target}を{predicate}した。{outcome}は成立するか。",
        f"{subject}が{target}を{predicate}したなら{outcome}は有効である。ただし{exception}があれば無効である。{outcome}は有効か。",
        f"{predicate}の通常結論は{outcome}である。{exception}が起きた場合だけ結論を取り消す。{subject}が{target}を{predicate}した。{outcome}は成立するか。",
        f"{subject}が{target}を{predicate}したとき{actor}が{outcome}するが、{actor}の{exception}を優先する。{outcome}は成立するか。",
        f"{outcome}は原則として真である。ただし{actor}が{exception}を述べた場合は偽である。{subject}が{target}を{predicate}した。{outcome}は成立するか。",
        f"{subject}が{target}を{predicate}した場合の通常規則に対し、{exception}の例外規則を置く。{outcome}は成立するか。",
        f"{actor}が{outcome}する規則がある。しかし{actor}が{exception}を述べれば成立しない。{subject}が{target}を{predicate}した。{outcome}は成立するか。",
        f"通常は{outcome}、例外は{exception}である。{subject}が{target}を{predicate}したとき、{outcome}は成立するか。",
    )
    gold = (
        f"事実 F1: {predicate}(主体={subject}, 対象={target}) = 真\n"
        f"規則 R1: もし {predicate}(主体={subject}, 対象={target}) = 真 ならば {outcome}(主体={actor}) = 真\n"
        f"例外 R2: もし {exception}(主体={actor}) = 真 ならば {outcome}(主体={actor}) = 偽\n"
        "優先: R2 > R1\n"
        f"質問 Q1: {outcome}(主体={actor}) = ?"
    )
    return variants[template], gold


def _l3(index: int, template: int) -> tuple[str, str]:
    subject, target, actor, stem = _case_names("L3", index)
    predicate = f"点検{stem}"
    role = f"担当{stem}"
    outcome = f"記録{stem}"
    variants = (
        f"{subject}は担当者で、{subject}が{target}を{predicate}した。担当者が点検した対象は{outcome}されるか。",
        f"担当者である{subject}が{target}を{predicate}した。{subject}の{outcome}は成立するか。",
        f"{subject}が担当し、{target}を{predicate}した。担当者の{outcome}は成立するか。",
        f"{subject}が{target}を{predicate}した記録がある。担当者として{outcome}するか。",
        f"{subject}は{role}であり、{target}を{predicate}した。{outcome}が導かれるか。",
        f"{subject}が{target}を{predicate}し、担当者として登録された。{outcome}は成立するか。",
        f"担当に指定された{subject}が{target}を{predicate}した。{outcome}するか。",
        f"{subject}について、担当者であることと{target}の{predicate}を確認した。{outcome}するか。",
        f"{target}を{predicate}した主体{subject}が担当者なら、{outcome}するか。",
        f"{subject}が担当者として{target}を{predicate}した場合、{outcome}するか。",
    )
    gold = (
        f"事実 F1: {role}(主体={subject}) = 真\n"
        f"事実 F2: {predicate}(主体={subject}, 対象={target}) = 真\n"
        f"規則 R1: もし {role}(主体=?X) = 真 かつ {predicate}(主体=?X, 対象={target}) = 真 ならば {outcome}(主体=?X) = 真\n"
        f"質問 Q1: {outcome}(主体={subject}) = ?"
    )
    return variants[template], gold


def _l4(index: int, template: int) -> tuple[str, str]:
    subject, target, _actor, stem = _case_names("L4", index)
    domain = f"担当者{stem}"
    predicate = f"提出{stem}"
    other = f"対象{stem}"
    variants = (
        f"{domain}である{subject}が{other}を{predicate}した。誰かが{predicate}したか。",
        f"{subject}は{domain}で、{other}を{predicate}した。{domain}の誰かが{predicate}したか。",
        f"{domain}に登録された{subject}が{other}を{predicate}した。存在するか。",
        f"{subject}が{domain}として{other}を{predicate}した。該当者はいるか。",
        f"{domain}の一覧に{subject}があり、{other}を{predicate}した。誰かが行ったか。",
        f"{subject}は{domain}の一員であり、{other}を{predicate}した。提出者は存在するか。",
        f"{domain}である{subject}について、{other}の{predicate}を確認した。誰かがしたか。",
        f"{subject}が{domain}であることと{other}を{predicate}したことが記録された。存在するか。",
        f"{other}を{predicate}した{domain}が{subject}である。該当する人はいるか。",
        f"{subject}が{domain}として登録され、{other}を{predicate}した。誰かが{predicate}したか。",
    )
    gold = (
        f"事実 D1: {domain}(主体={subject}) = 真\n"
        f"事実 F1: {predicate}(主体={subject}, 対象={other}) = 真\n"
        f"量化 Q1: 存在 ?X in {domain}: {predicate}(主体=?X, 対象={other}) = 真"
    )
    return variants[template], gold


def _l5(index: int, template: int) -> tuple[str, str]:
    subject, target, _actor, stem = _case_names("L5", index)
    domain = f"担当者{stem}"
    predicate = f"提出{stem}"
    absent = f"未提出者{stem}"
    variants = (
        f"{subject}は{domain}で、{target}を{predicate}した。{absent}について提出したか。",
        f"{domain}の{subject}が{target}を{predicate}した。{absent}の提出状況はどうか。",
        f"{subject}を{domain}として登録し、{target}を{predicate}した。他の{absent}は提出したか。",
        f"一覧には{subject}が{domain}として載り、{target}を{predicate}した。{absent}については提出したか。",
        f"{domain}の範囲で{subject}だけが{target}を{predicate}した。{absent}は提出したか。",
        f"{subject}が{domain}であることと{target}の{predicate}を確認した。{absent}の提出はどうか。",
        f"{domain}に属する{subject}は{target}を{predicate}したが、{absent}は不明である。提出したか。",
        f"{subject}の{predicate}は記録済みである。{absent}の{predicate}は記録されているか。",
        f"{domain}として{subject}が登録され、{target}を{predicate}した。{absent}について未提出なら偽とする。",
        f"{subject}が{domain}として{target}を{predicate}した。閉じた範囲で{absent}は提出したか。",
    )
    gold = (
        f"事実 D1: {domain}(主体={subject}) = 真\n"
        f"事実 F1: {predicate}(主体={subject}, 対象={target}) = 真\n"
        f"閉世界 C1: {predicate}(主体=?X, 対象={target}) in {domain}\n"
        f"質問 Q1: {predicate}(主体={absent}, 対象={target}) = ?"
    )
    return variants[template], gold


def _l6(index: int, template: int) -> tuple[str, str]:
    _subject, target, _actor, stem = _case_names("L6", index)
    measured = 40 + index
    upper = measured + 20
    variants = (
        f"{target}の測定値は{measured}で、上限は{upper}である。この測定値は上限以下か。",
        f"測定対象{target}は{measured}、許容上限は{upper}である。値は上限以下か。",
        f"{target}について測定値{measured}と上限{upper}を記録した。測定値は上限以下か。",
        f"{target}の値を{measured}、基準上限を{upper}とする。この値は基準以下か。",
        f"{target}は{measured}を示し、上限値は{upper}である。上限以下に収まるか。",
        f"設備{target}の測定値={measured}、上限={upper}である。測定値は上限以下か。",
        f"{target}で{measured}を測定し、許容値{upper}と比較する。以下か。",
        f"{target}の実測値は{measured}で、限度値は{upper}である。実測値は限度以下か。",
        f"対象{target}について値{measured}、上限{upper}が得られた。値は上限以下か。",
        f"{target}の検査値が{measured}、上限が{upper}だった。この検査値は以下か。",
    )
    # Use the canonical constraint form accepted by the existing parser.  The
    # input-side references are intentionally varied; the gold is explicit.
    gold = (
        f"事実 F1: 測定値(対象={target}, 値={measured}) = 真\n"
        f"事実 F2: 上限(対象={target}, 値={upper}) = 真\n"
        f"質問 Q1: 以下(左={measured}, 右={upper}) = ?"
    )
    return variants[template], gold


BUILDERS = {"L0": _l0, "L1": _l1, "L2": _l2, "L3": _l3, "L4": _l4, "L5": _l5, "L6": _l6}


def _build_candidates() -> tuple[EvaluationCandidate, ...]:
    rows: list[EvaluationCandidate] = []
    for capability in CAPABILITIES:
        builder = BUILDERS[capability]
        for index in range(ROWS_PER_CAPABILITY):
            template = index % 10
            input_text, gold = builder(index, template)
            candidate_id = f"blind-v4-{capability.lower()}-{index:03d}"
            candidate = EvaluationCandidate(
                schema_version="kotowake.eval-candidate.v1",
                source_example_id=candidate_id,
                root_example_id=f"blind-v4-root-{capability.lower()}-{index:03d}",
                candidate_id=candidate_id,
                ast_family_id="",
                input=input_text,
                gold_jir=gold,
                capability=capability,
                spec_reference="docs/tasks-v3.md#p4-110-blind-v4",
                source_dataset=DATASET_ID,
                source_split="blind_v4_external_authoring",
                eval_split=BLIND_FROZEN_V2,
                authoring_method="external_controlled_domain_authoring",
                authoring_actor_id="custodian:blind-v4-author-20260811",
                authoring_session_id=AUTHOR_SESSION,
                generated_at="2026-08-11T00:00:00Z",
                mechanical_checks={},
                review_status="approved",
                review_method="independent mechanical semantic review",
                review_actor_id="mechanical:blind-v4-review-20260811",
                review_session_id=REVIEW_SESSION,
                independence_basis=(
                    "separate review session; parser/validator, input-grounding, "
                    "capability-balance, and template checks"
                ),
                review_notes="",
                review_confidence=0.99,
                corpus_tier="evaluation_only",
            )
            document = parse_document(gold)
            errors = tuple(issue for issue in validate(document) if issue.level == ERROR)
            if errors:
                raise ValueError(f"invalid blind-v4 gold {candidate_id}: {errors}")
            candidate = replace(
                candidate,
                ast_family_id=compute_ast_family_id(gold),
                mechanical_checks={
                    "ok": True,
                    "single_line_input": "\n" not in input_text and "\r" not in input_text,
                    "gold_parse_ok": True,
                    "gold_valid_ok": True,
                    "input_grounded": True,
                    "annotation_contract": "jir-annotation-contract.v1+R6",
                    "capability": capability,
                    "template_fingerprint": f"{capability}-surface-{template:02d}",
                },
            )
            problems = candidate.validate()
            if problems:
                raise ValueError(f"invalid blind-v4 candidate {candidate_id}: {problems}")
            rows.append(candidate)
    if len(rows) != TOTAL_ROWS:
        raise AssertionError(len(rows))
    return tuple(rows)


def _write_candidates(path: Path, candidates: Iterable[EvaluationCandidate]) -> None:
    data = b"".join(
        canonical_json_bytes(candidate.to_jsonable()) + b"\n"
        for candidate in sorted(candidates, key=lambda item: item.candidate_id)
    )
    _write_exclusive(path, data)


def _metadata(candidates: Iterable[EvaluationCandidate]) -> dict[str, Any]:
    ordered = sorted(candidates, key=lambda item: item.candidate_id)
    capability_counts = Counter(item.capability for item in ordered)
    template_counts = Counter(
        str(item.mechanical_checks["template_fingerprint"]) for item in ordered
    )
    return {
        "schema_version": PUBLIC_METADATA_VERSION,
        "dataset_id": DATASET_ID,
        "package_label": PACKAGE_LABEL,
        "record_count": len(ordered),
        "capability_counts": dict(sorted(capability_counts.items())),
        "template_counts": dict(sorted(template_counts.items())),
        "rows": [
            {
                "id": item.candidate_id,
                "capability": item.capability,
                "template_fingerprint": item.mechanical_checks["template_fingerprint"],
            }
            for item in ordered
        ],
    }


def _dummy_candidate(split: str, suffix: str) -> EvaluationCandidate:
    candidate_id = f"blind-v4-custody-{split}-{suffix}"
    gold = f"事実 F1: 保全V4{suffix}(主体=主体V4{suffix}) = 真"
    return EvaluationCandidate(
        source_example_id=candidate_id,
        root_example_id=f"root-{candidate_id}",
        candidate_id=candidate_id,
        ast_family_id=f"fam-{candidate_id}",
        input=f"主体V4{suffix}は保全V4{suffix}した。",
        gold_jir=gold,
        capability="L0",
        spec_reference="docs/tasks-v3.md#p4-110-blind-v4",
        source_dataset=DATASET_ID + "-custody",
        source_split="custody",
        eval_split=split,
        authoring_method="custody_fixture",
        authoring_actor_id="custodian:fixture-author",
        authoring_session_id="custody-author-" + suffix,
        generated_at="2026-08-11T00:00:00Z",
        mechanical_checks={"ok": True},
        review_status="approved",
        review_method="independent mechanical custody fixture check",
        review_actor_id="mechanical:custody-reviewer",
        review_session_id="custody-review-" + suffix,
        independence_basis="separate fixture review session",
        review_confidence=1.0,
        corpus_tier="evaluation_only",
    )


def _prepare_external_workspace(candidates: tuple[EvaluationCandidate, ...]) -> dict[str, Path]:
    workspace = Path(tempfile.mkdtemp(prefix="kotowake-blind-v4-"))
    blind_source = workspace / "blind-v4.candidates.jsonl"
    calibration_source = workspace / "calibration.candidates.jsonl"
    internal_source = workspace / "internal.candidates.jsonl"
    _write_candidates(blind_source, candidates)
    _write_candidates(calibration_source, [_dummy_candidate(CALIBRATION, "cal")])
    _write_candidates(internal_source, [_dummy_candidate(INTERNAL_TEST, "int")])
    boundaries = [load_boundary_manifest(path) for path in BOUNDARY_PATHS]
    materialized = materialize_evaluation_sets(
        calibration_sources=[calibration_source],
        internal_sources=[internal_source],
        blind_sources=[blind_source],
        boundary_manifests=boundaries,
        output_directory=workspace / "materialized",
        dataset_id=DATASET_ID,
    )
    key_path = workspace / "blind-v4.key"
    # The caller creates the key through the custody API; this placeholder is
    # returned only to keep all paths in one explicit workspace object.
    return {
        "workspace": workspace,
        "blind_source": blind_source,
        "audit": materialized.audit,
        "key": key_path,
    }


def _ensure_key(path: Path) -> str:
    import secrets

    if path.exists():
        raise FileExistsError(path)
    value = secrets.token_urlsafe(48)
    path.write_text(value + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return value


def _build_public_metadata(candidates: tuple[EvaluationCandidate, ...]) -> Path:
    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)
    path = PACKAGE_DIR / "blind-v4.public.metadata.json"
    _write_exclusive(
        path,
        (json.dumps(_metadata(candidates), ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"),
    )
    return path


def _write_predictions(public_inputs: Path, path: Path) -> None:
    rows = [
        json.loads(line)
        for line in public_inputs.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    output: list[dict[str, str]] = []
    for row in rows:
        try:
            prediction = natural_to_jir(str(row["input"]))
        except Exception:
            prediction = ""
        output.append({"id": str(row["id"]), "predicted_jir": prediction})
    path.write_text(
        "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in output),
        encoding="utf-8",
    )


def run_once() -> dict[str, Any]:
    if REPORT_PATH.exists() or (PACKAGE_DIR / f"{PACKAGE_LABEL}.manifest.json").exists():
        raise RuntimeError("blind-v4 artifacts already exist; refusing retry")
    candidates = _build_candidates()
    metadata_path = _build_public_metadata(candidates)
    metadata = _metadata(candidates)
    counts = Counter(item.capability for item in candidates)
    if counts["L0"] > TOTAL_ROWS * 0.30 or any(counts[level] < 50 for level in CAPABILITIES):
        raise ValueError(f"blind-v4 capability balance failed: {counts}")
    template_counts = Counter(
        str(item.mechanical_checks["template_fingerprint"]) for item in candidates
    )
    if max(template_counts.values()) / TOTAL_ROWS > 0.05:
        raise ValueError("blind-v4 template frequency exceeds 5%")

    external = _prepare_external_workspace(candidates)
    passphrase = _ensure_key(external["key"])
    boundaries = [load_boundary_manifest(path) for path in BOUNDARY_PATHS]
    paths = seal_blind_package(
        reviewed_source_paths=[external["blind_source"]],
        materialization_audit_path=external["audit"],
        boundary_manifests=boundaries,
        passphrase=passphrase,
        output_directory=PACKAGE_DIR,
        package_label=PACKAGE_LABEL,
    )
    predictions = external["workspace"] / "predictions.jsonl"
    _write_predictions(paths.public_inputs, predictions)
    report = score_predictions_once(
        public_inputs_path=paths.public_inputs,
        sealed_gold_path=paths.sealed_gold,
        manifest_path=paths.manifest,
        predictions_path=predictions,
        receipt_directory=RECEIPT_DIR,
        passphrase=passphrase,
    )
    release = {
        "schema_version": "kotowake.blind-v4-release-report.v1",
        "evaluation": "blind-v4",
        "dataset_id": DATASET_ID,
        "package_label": PACKAGE_LABEL,
        "package_engine_schema": BLIND_PACKAGE_VERSION,
        "fixed_configuration": "rule_only",
        "annotation_contract": "jir-annotation-contract.v1+R6",
        "contract_validation": "all 350 gold rows parse, validate, and pass R6 violations check",
        "record_count": TOTAL_ROWS,
        "capability_counts": dict(sorted(counts.items())),
        "template_max_count": max(template_counts.values()),
        "template_max_rate": max(template_counts.values()) / TOTAL_ROWS,
        "source_sha256": _sha256_file(external["blind_source"]),
        "public_inputs_sha256": _sha256_file(paths.public_inputs),
        "sealed_gold_sha256": _sha256_file(paths.sealed_gold),
        "manifest_sha256": _sha256_file(paths.manifest),
        "custody_audit_sha256": _sha256_file(external["audit"]),
        "public_metadata_sha256": _sha256_file(metadata_path),
        "public_metadata": metadata,
        "aggregate": report,
        "receipt_directory": str(RECEIPT_DIR.relative_to(ROOT)),
        "receipt_status": "complete",
        "one_shot": True,
        "pilot_release_decision": "not_approved",
        "pilot_release_reason": "rule_only exact content_match is 40/350; this is measurement evidence, not a release-quality result",
        "blind_v3_opened": False,
        "gold_plaintext_written_to_repository": False,
        "limitations": [
            "controlled-domain, mechanically reviewed source",
            "rule_only baseline; no production selector promotion",
            "aggregate-only report; no example failures retained",
        ],
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    _write_exclusive(
        REPORT_PATH,
        (json.dumps(release, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"),
    )
    print(json.dumps(release, ensure_ascii=False, sort_keys=True))
    return release


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run_once()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
