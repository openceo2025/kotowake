"""Non-destructive tier rebuild regression tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from kotowake.v2.corpus.migrate import read_records, write_records
from kotowake.v2.corpus.provenance import (
    CandidateRecord,
    CorpusTier,
    MechanicalChecks,
    ReviewStatus,
)
from kotowake.v2.corpus.rebuild import rebuild_tiers

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "corpus_rebuild_tiers.py"


def _passing_checks() -> MechanicalChecks:
    return MechanicalChecks(
        single_line=True, non_empty=True, differs_from_original=True
    )


def _record(index: int, **overrides) -> CandidateRecord:
    base = dict(
        source_example_id=f"source-{index}",
        original="佐藤が報告書を提出した。",
        paraphrase=f"報告書は佐藤が提出しました（{index}）。",
        gold_jir="事実 F1: 提出する(主体=佐藤, 対象=報告書) = 真",
        source_dataset="fixture.jsonl",
        source_split="train",
        persona="keigo",
        generator_model="model-a",
        judge_model="model-b",
        generator_prompt_version="gen.v1",
        judge_prompt_version="judge.v1",
        generated_at="2026-08-01T00:00:00+00:00",
        judge_verdict="ACCEPT",
        review_status=ReviewStatus.APPROVED,
        review_method="independent:model-b",
        mechanical_checks=_passing_checks(),
        corpus_tier=CorpusTier.TRAIN,
    )
    base.update(overrides)
    return CandidateRecord(**base).with_computed_ids()


def test_rebuild_quarantines_bad_held_out_and_keeps_clean_held_out():
    bad = _record(
        1,
        source_split="dev_eval",
        review_status=ReviewStatus.REJECTED,
        corpus_tier=CorpusTier.DEV_EVAL,
    )
    clean = _record(
        2, source_split="dev_eval", corpus_tier=CorpusTier.DEV_EVAL
    )

    result = rebuild_tiers([bad, clean])

    assert result.records[0].corpus_tier is CorpusTier.QUARANTINE
    assert result.records[1].corpus_tier is CorpusTier.DEV_EVAL
    assert result.summary.moved == {"dev_eval->quarantine": 1}
    assert result.summary.moved_by_reason == {
        "dev_eval->quarantine|human_review_rejected": 1
    }


def test_rebuild_reruns_mechanical_checks_instead_of_trusting_saved_flags():
    record = _record(
        1,
        source_split="dev_eval",
        paraphrase="佐藤は報告書を提出していない。",
        mechanical_checks=_passing_checks(),
        corpus_tier=CorpusTier.DEV_EVAL,
    )

    result = rebuild_tiers([record])

    rebuilt = result.records[0]
    assert rebuilt.corpus_tier is CorpusTier.QUARANTINE
    assert "negation_introduced" in rebuilt.mechanical_checks.failures
    assert result.summary.mechanical_failures_by_source_split == {"dev_eval": 1}


def test_rebuild_applies_duplicate_and_held_out_family_leak_checks():
    held_out = _record(
        1, source_split="dev_eval", corpus_tier=CorpusTier.DEV_EVAL
    )
    leaked = _record(
        2,
        gold_jir=held_out.gold_jir,
        corpus_tier=CorpusTier.TRAIN,
    )
    duplicate = _record(
        1,
        source_split="dev_eval",
        corpus_tier=CorpusTier.DEV_EVAL,
    )

    result = rebuild_tiers([held_out, leaked, duplicate])

    assert [r.corpus_tier for r in result.records] == [
        CorpusTier.DEV_EVAL,
        CorpusTier.QUARANTINE,
        CorpusTier.QUARANTINE,
    ]
    assert result.summary.split_leaks == 1
    assert result.summary.duplicates == 1
    assert result.summary.duplicate_candidate_ids == (duplicate.candidate_id,)


def test_cli_writes_fresh_artifacts_and_refuses_overwrite(tmp_path: Path):
    source = tmp_path / "judged.jsonl"
    output = tmp_path / "judged_tierfix_v1.jsonl"
    report = tmp_path / "judged_tierfix_v1.report.json"
    frozen_seal = tmp_path / "frozen-seal.json"
    write_records(
        [
            _record(
                1,
                source_split="dev_eval",
                review_status=ReviewStatus.REJECTED,
                corpus_tier=CorpusTier.DEV_EVAL,
            )
        ],
        source,
    )
    frozen_seal.write_text(
        json.dumps(
            {"state": "sealed", "boundary": {"ast_family_id": ["fam-other"]}}
        ),
        encoding="utf-8",
    )
    command = [
        sys.executable,
        str(SCRIPT),
        "--records",
        str(source),
        "--output",
        str(output),
        "--report",
        str(report),
        "--frozen-seal",
        str(frozen_seal),
    ]

    completed = subprocess.run(command, check=True, text=True, capture_output=True)

    assert output.exists()
    assert read_records(output)[0].corpus_tier is CorpusTier.QUARANTINE
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["moved"] == {"dev_eval->quarantine": 1}
    original_output = output.read_bytes()

    repeated = subprocess.run(command, check=False, text=True, capture_output=True)
    assert repeated.returncode != 0
    assert output.read_bytes() == original_output


def test_cli_refuses_to_use_input_as_output(tmp_path: Path):
    source = tmp_path / "judged.jsonl"
    frozen_seal = tmp_path / "frozen-seal.json"
    write_records([_record(1)], source)
    frozen_seal.write_text(
        json.dumps(
            {"state": "sealed", "boundary": {"ast_family_id": ["fam-other"]}}
        ),
        encoding="utf-8",
    )
    before = source.read_bytes()

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--records",
            str(source),
            "--output",
            str(source),
            "--frozen-seal",
            str(frozen_seal),
        ],
        check=False,
        text=True,
        capture_output=True,
    )

    assert completed.returncode != 0
    assert source.read_bytes() == before
