"""P4-090D: 監査レポートのテスト（完了条件10）。"""

from kotowake.v2.corpus.audit import build_audit_report
from kotowake.v2.corpus.gates import run_mechanical_checks
from kotowake.v2.corpus.migrate import migrate_legacy_record
from kotowake.v2.corpus.provenance import (
    CandidateRecord,
    CorpusTier,
    MechanicalChecks,
    ReviewStatus,
)

GOLD = "事実 F1: 提出する(主体=佐藤, 対象=報告書) = 真"


def _clean(**overrides) -> CandidateRecord:
    base = dict(
        source_example_id="dev-l0-e-001",
        original="佐藤が報告書を提出した。",
        paraphrase="報告書は佐藤が提出しました。",
        gold_jir=GOLD,
        source_dataset="examples/v2_dev_tune.jsonl",
        source_split="train",
        persona="keigo",
        generator_model="model-a",
        judge_model="model-b",
        generator_prompt_version="gen.v1",
        judge_prompt_version="judge.v1",
        generated_at="2026-07-26T00:00:00+00:00",
        judge_verdict="ACCEPT",
        mechanical_checks=MechanicalChecks(
            single_line=True, non_empty=True, differs_from_original=True
        ),
    )
    base.update(overrides)
    return CandidateRecord(**base).with_computed_ids()


class TestAuditCounts:
    def test_counts_tiers(self):
        records = [
            _clean(),
            _clean(paraphrase="別の言い換えです。", judge_verdict="REJECT"),
            _clean(paraphrase="三つ目の言い換えです。", generator_model=""),
        ]
        report = build_audit_report(records)
        assert report.total == 3
        assert report.by_tier[str(CorpusTier.TRAIN)] == 1
        assert report.by_tier[str(CorpusTier.PROBE)] == 1
        assert report.by_tier[str(CorpusTier.QUARANTINE)] == 1

    def test_counts_same_model(self):
        records = [_clean(generator_model="m", judge_model="m")]
        assert build_audit_report(records).same_model_generator_judge == 1

    def test_counts_missing_provenance(self):
        report = build_audit_report([_clean(generator_model="")])
        assert report.missing_provenance["generator_model"] == 1

    def test_counts_multiline_violations(self):
        record = CandidateRecord(
            source_example_id="e", original="原文。", paraphrase="A。\nB。", gold_jir=GOLD
        ).with_computed_ids()
        assert build_audit_report([record]).multiline_violations == 1

    def test_counts_duplicates(self):
        records = [_clean(), _clean()]
        report = build_audit_report(records)
        assert report.duplicates == 1
        # 重複した方は train に上がらない
        assert report.by_tier[str(CorpusTier.QUARANTINE)] == 1

    def test_records_quarantine_reasons(self):
        report = build_audit_report([_clean(generator_model="")])
        assert "missing_provenance" in report.quarantine_reasons

    def test_by_tier_and_split(self):
        report = build_audit_report([_clean(source_split="train")])
        assert report.by_tier_and_split[str(CorpusTier.TRAIN)]["train"] == 1

    def test_unresolved_family_counted(self):
        report = build_audit_report([_clean(gold_jir="これはJIRではない")])
        assert report.unresolved_ast_family == 1


class TestReviewSample:
    def test_sample_is_deterministic(self):
        records = migrate_legacy_record(
            {
                "original": "前田は安全管理表に目を通した。",
                "gold_jir": "事実 F1: 目を通す(主体=前田, 対象=安全管理表) = 真",
                "paraphrase": "\n".join(f"言い換え{i}。" for i in range(6)),
                "persona": "colloquial",
            },
            source_dataset="legacy",
        )
        first = build_audit_report(records).review_sample_ids
        second = build_audit_report(records).review_sample_ids
        assert first == second
        assert first == tuple(sorted(first))

    def test_only_unreviewed_records_are_sampled(self):
        reviewed = _clean(
            generator_model="",
            review_status=ReviewStatus.APPROVED,
            review_method="human",
        )
        report = build_audit_report([reviewed])
        assert reviewed.candidate_id not in report.review_sample_ids


class TestRendering:
    def test_render_contains_key_sections(self):
        text = build_audit_report([_clean()]).render()
        for heading in (
            "# Corpus Audit",
            "Records by corpus tier",
            "Integrity violations",
            "Why records remain quarantined",
            "Split family overlap",
        ):
            assert heading in text

    def test_render_warns_against_reading_accept_rate_as_quality(self):
        text = build_audit_report([_clean()]).render()
        assert "受理率は意味的正しさを測らない" in text

    def test_render_reports_overlap(self):
        report = build_audit_report(
            [_clean()], family_overlap={"train|dev_eval": {"ast_family_id": ["fam-x"]}}
        )
        assert "fam" not in report.render() or "ast_family_id" in report.render()
        assert report.family_overlap["train|dev_eval"]["ast_family_id"] == 1

    def test_render_states_zero_overlap_when_clean(self):
        text = build_audit_report([_clean()], family_overlap={"train|dev_eval": {}}).render()
        assert "重なりは検出されなかった" in text

    def test_jsonable_roundtrip_keys(self):
        payload = build_audit_report([_clean()]).to_jsonable()
        for key in (
            "total", "by_tier", "by_tier_and_split", "multiline_violations",
            "missing_provenance", "same_model_generator_judge", "duplicates",
            "family_overlap", "quarantine_reasons", "review_sample_ids",
        ):
            assert key in payload


class TestAuditRecomputesTier:
    def test_stored_tier_is_not_trusted(self):
        # corpus_tier=train と書かれていても、ゲートが通らなければ train に数えない
        lying = _clean(generator_model="", corpus_tier=CorpusTier.TRAIN)
        report = build_audit_report([lying])
        assert report.by_tier.get(str(CorpusTier.TRAIN), 0) == 0
        assert report.by_tier[str(CorpusTier.QUARANTINE)] == 1
