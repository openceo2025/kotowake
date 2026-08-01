"""P4-090D: 機械的検査と昇格規則のテスト。

完了条件3（row-46 の意味改変候補が train に入れない）と
完了条件4（生成器==判定器は人手レビュー無しに train へ上がらない）をここで固定する。
"""

import pytest

from kotowake.v2.corpus.gates import decide_tier, run_mechanical_checks
from kotowake.v2.corpus.provenance import (
    CandidateRecord,
    CorpusTier,
    MechanicalChecks,
    ReviewStatus,
)

GOLD = "事実 F1: 目を通す(主体=前田, 対象=安全管理表) = 真"

# data/paraphrase_factory/accepted.jsonl の 46 行目（実データ）。
ROW46_ORIGINAL = "前田は安全管理表に目を通した。前田は安全管理表を確認したか？"
ROW46_MEANING_SHIFT = "前田は安全管理表を一読した。しかし、確認まではしていないのではないか？"


def _passing_checks() -> MechanicalChecks:
    return MechanicalChecks(
        single_line=True, non_empty=True, differs_from_original=True
    )


def _record(**overrides) -> CandidateRecord:
    base = dict(
        source_example_id="dev-l0-e-001",
        original="佐藤が報告書を提出した。",
        paraphrase="報告書は佐藤が提出しました。",
        gold_jir="事実 F1: 提出する(主体=佐藤, 対象=報告書) = 真",
        source_dataset="examples/v2_dev_tune.jsonl",
        source_split="train",
        persona="keigo",
        generator_model="model-a",
        judge_model="model-b",
        generator_prompt_version="gen.v1",
        judge_prompt_version="judge.v1",
        generated_at="2026-07-26T00:00:00+00:00",
        judge_verdict="ACCEPT",
        mechanical_checks=_passing_checks(),
    )
    base.update(overrides)
    return CandidateRecord(**base).with_computed_ids()


class TestMechanicalChecks:
    def test_clean_paraphrase_passes(self):
        checks = run_mechanical_checks("佐藤が報告書を提出した。", "報告書は佐藤が提出しました。")
        assert checks.ok, checks.failures

    def test_newline_fails(self):
        checks = run_mechanical_checks("原文。", "一行目。\n二行目。")
        assert not checks.ok
        assert "contains_newline" in checks.failures

    def test_empty_fails(self):
        assert not run_mechanical_checks("原文。", "   ").ok

    def test_identical_fails(self):
        assert not run_mechanical_checks("原文。", "原文。").ok

    def test_date_loss_fails(self):
        checks = run_mechanical_checks(
            "2026-07-26 までに提出する。", "期限までに提出する。"
        )
        assert not checks.ok
        assert any(f.startswith("dates_lost") for f in checks.failures)

    def test_number_loss_fails(self):
        checks = run_mechanical_checks("3件の報告書を提出した。", "報告書を提出した。")
        assert not checks.ok
        assert any(f.startswith("numbers_lost") for f in checks.failures)

    def test_kanji_number_is_accepted_substitute(self):
        # 「3件」→「三件」は言い換えであって欠落ではない
        checks = run_mechanical_checks("3件を提出した。", "三件を提出しました。")
        assert checks.numbers_preserved, checks.failures

    def test_ascii_entity_loss_fails(self):
        checks = run_mechanical_checks("ACME社と契約した。", "先方と契約した。")
        assert not checks.ok
        assert any(f.startswith("entities_lost") for f in checks.failures)

    def test_negation_introduction_fails(self):
        checks = run_mechanical_checks("提出した。", "提出していない。")
        assert not checks.ok
        assert "negation_introduced" in checks.failures

    def test_negation_removal_fails(self):
        checks = run_mechanical_checks("提出していない。", "提出した。")
        assert "negation_removed" in checks.failures

    def test_modality_introduction_fails(self):
        checks = run_mechanical_checks("提出した。", "提出したかもしれない。")
        assert not checks.ok
        assert any(f.startswith("modality_changed") for f in checks.failures)

    def test_modality_removal_fails(self):
        # 「とは限らない」（不明）を落とすのは最重度のバグ方向の変化
        checks = run_mechanical_checks("提出したとは限らない。", "提出した。")
        assert any(f.startswith("modality_changed") for f in checks.failures)

    def test_question_darou_is_not_treated_as_presumption(self):
        # 「〜だろうか」は疑問形であって推定ではない
        checks = run_mechanical_checks("提出したか？", "提出したのだろうか？")
        assert checks.modality_preserved, checks.failures


class TestRow46CannotEnterTrain:
    """完了条件3: 既知の意味改変候補が train tier に入れないこと。"""

    def test_mechanical_checks_reject_it(self):
        checks = run_mechanical_checks(ROW46_ORIGINAL, ROW46_MEANING_SHIFT)
        assert not checks.ok
        assert "negation_introduced" in checks.failures

    def test_tier_is_quarantine_even_with_judge_accept(self):
        record = _record(
            original=ROW46_ORIGINAL,
            paraphrase=ROW46_MEANING_SHIFT,
            gold_jir=GOLD,
            judge_verdict="ACCEPT",
            judge_confidence=1.0,
            mechanical_checks=run_mechanical_checks(ROW46_ORIGINAL, ROW46_MEANING_SHIFT),
        )
        decision = decide_tier(record)
        assert decision.tier is CorpusTier.QUARANTINE
        assert "mechanical_checks_failed" in decision.reasons

    def test_human_approval_cannot_override_mechanical_failure(self):
        # 人手承認があっても、決定的検査に落ちたものは train に上がらない
        record = _record(
            original=ROW46_ORIGINAL,
            paraphrase=ROW46_MEANING_SHIFT,
            gold_jir=GOLD,
            judge_verdict="ACCEPT",
            review_status=ReviewStatus.APPROVED,
            review_method="human:spot-check",
            mechanical_checks=run_mechanical_checks(ROW46_ORIGINAL, ROW46_MEANING_SHIFT),
        )
        assert decide_tier(record).tier is not CorpusTier.TRAIN


class TestSameModelGate:
    """完了条件4: 生成器==判定器は人手レビュー記録なしに train へ上がらない。"""

    def test_same_model_without_review_is_probe(self):
        record = _record(generator_model="deepseek-v4-pro", judge_model="deepseek-v4-pro")
        decision = decide_tier(record)
        assert decision.tier is CorpusTier.PROBE
        assert "generator_equals_judge_without_human_review" in decision.reasons

    def test_same_model_with_recorded_review_can_train(self):
        record = _record(
            generator_model="deepseek-v4-pro",
            judge_model="deepseek-v4-pro",
            review_status=ReviewStatus.APPROVED,
            review_method="human:double-check",
        )
        assert decide_tier(record).tier is CorpusTier.TRAIN

    def test_approval_without_recorded_method_is_not_enough(self):
        record = _record(
            generator_model="deepseek-v4-pro",
            judge_model="deepseek-v4-pro",
            review_status=ReviewStatus.APPROVED,
            review_method="",
        )
        assert decide_tier(record).tier is CorpusTier.PROBE

    def test_independent_judge_needs_no_human_review(self):
        assert decide_tier(_record()).tier is CorpusTier.TRAIN


class TestTierDecision:
    def test_clean_record_reaches_train(self):
        decision = decide_tier(_record())
        assert decision.tier is CorpusTier.TRAIN
        assert "all_gates_passed" in decision.reasons

    def test_schema_violation_quarantines(self):
        assert decide_tier(_record(paraphrase="A。\nB。")).tier is CorpusTier.QUARANTINE

    def test_missing_provenance_quarantines(self):
        assert decide_tier(_record(generator_model="")).tier is CorpusTier.QUARANTINE

    def test_duplicate_quarantines(self):
        assert decide_tier(_record(), duplicate=True).tier is CorpusTier.QUARANTINE

    def test_leak_quarantines(self):
        assert decide_tier(_record(), leaked=True).tier is CorpusTier.QUARANTINE

    def test_unresolved_ast_family_quarantines(self):
        record = _record(gold_jir="これはJIRではない")
        assert not record.ast_family_id
        decision = decide_tier(record)
        assert decision.tier is CorpusTier.QUARANTINE
        assert "ast_family_unresolved" in decision.reasons

    def test_judge_reject_is_probe_not_train(self):
        decision = decide_tier(_record(judge_verdict="REJECT"))
        assert decision.tier is CorpusTier.PROBE

    def test_missing_verdict_is_probe(self):
        assert decide_tier(_record(judge_verdict="")).tier is CorpusTier.PROBE

    def test_pending_review_quarantines(self):
        record = _record(review_status=ReviewStatus.PENDING)
        assert decide_tier(record).tier is CorpusTier.QUARANTINE

    def test_rejected_review_quarantines(self):
        record = _record(review_status=ReviewStatus.REJECTED)
        assert decide_tier(record).tier is CorpusTier.QUARANTINE

    def test_unrun_mechanical_checks_quarantine(self):
        # 既定値の MechanicalChecks（未実施）を合格と誤読しないこと
        record = _record(mechanical_checks=MechanicalChecks())
        decision = decide_tier(record)
        assert decision.tier is CorpusTier.QUARANTINE
        assert "mechanical_checks_not_run" in decision.reasons

    @pytest.mark.parametrize(
        "split,expected",
        [
            ("dev_eval", CorpusTier.DEV_EVAL),
            ("eval_frozen", CorpusTier.FROZEN_EVAL),
            ("frozen_eval", CorpusTier.FROZEN_EVAL),
        ],
    )
    def test_held_out_splits_never_train(self, split, expected):
        record = _record(
            source_split=split,
            review_status=ReviewStatus.APPROVED,
            review_method="independent_model:review-session-2",
        )
        assert decide_tier(record).tier is expected

    @pytest.mark.parametrize(
        "overrides,kwargs,reason",
        [
            ({"paraphrase": "A。\nB。"}, {}, "paraphrase_contains_newline"),
            ({"generator_model": ""}, {}, "missing_provenance:generator_model"),
            ({"review_status": ReviewStatus.REJECTED}, {}, "human_review_rejected"),
            ({"review_status": ReviewStatus.PENDING}, {}, "human_review_pending"),
            ({"mechanical_checks": MechanicalChecks()}, {}, "mechanical_checks_not_run"),
            ({}, {"duplicate": True}, "duplicate"),
            ({}, {"leaked": True}, "split_leak"),
        ],
    )
    def test_invalid_held_out_record_is_quarantined(
        self, overrides, kwargs, reason
    ):
        record = _record(source_split="dev_eval", **overrides)
        decision = decide_tier(record, **kwargs)
        assert decision.tier is CorpusTier.QUARANTINE
        assert reason in decision.reasons

    def test_mechanical_failure_precedes_frozen_assignment(self):
        record = _record(
            source_split="eval_frozen",
            mechanical_checks=run_mechanical_checks("提出した。", "提出していない。"),
        )
        decision = decide_tier(record)
        assert decision.tier is CorpusTier.QUARANTINE
        assert "mechanical_checks_failed" in decision.reasons

    @pytest.mark.parametrize(
        "overrides,reason",
        [
            ({"judge_verdict": ""}, "held_out_judge_verdict:missing"),
            ({"judge_verdict": "REJECT"}, "held_out_judge_verdict:REJECT"),
            (
                {"review_status": ReviewStatus.NONE},
                "held_out_review_status:none",
            ),
            (
                {"review_status": ReviewStatus.APPROVED, "review_method": ""},
                "held_out_review_method_not_recorded",
            ),
        ],
    )
    def test_held_out_requires_individual_approval_evidence(self, overrides, reason):
        decision = decide_tier(_record(source_split="dev_eval", **overrides))
        assert decision.tier is CorpusTier.QUARANTINE
        assert reason in decision.reasons
