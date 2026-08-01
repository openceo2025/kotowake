"""P4-090A/E: 生成パイプラインのテスト。

完了条件7: API テストはネットワーク不要。ここでは caller を注入し、
実際の HTTP 呼び出しは一切行わない。
"""

import json

from kotowake.v2.corpus.factory import (
    GENERATOR_PROMPT_VERSION,
    JUDGE_PROMPT_VERSION,
    generate_candidates,
    parse_judge_verdict,
)
from kotowake.v2.corpus.provenance import CorpusTier

ORIGINAL = "佐藤が報告書を提出した。"
GOLD = "事実 F1: 提出する(主体=佐藤, 対象=報告書) = 真"


def _generator(texts):
    def call(messages):
        assert messages[0]["role"] == "system"
        return json.dumps({"paraphrases": list(texts)}, ensure_ascii=False)

    return call


def _judge(verdict="ACCEPT", confidence=0.9):
    calls: list[str] = []

    def call(messages):
        calls.append(messages[-1]["content"])
        return json.dumps(
            {"verdict": verdict, "reason": "理由", "confidence": confidence},
            ensure_ascii=False,
        )

    call.calls = calls  # type: ignore[attr-defined]
    return call


def _run(texts, judge=None, k=3, **overrides):
    kwargs = dict(
        source_example_id="dev-l0-e-001",
        original=ORIGINAL,
        gold_jir=GOLD,
        source_dataset="examples/v2_dev_tune.jsonl",
        source_split="train",
        persona="keigo",
        k=k,
        generator=_generator(texts),
        judge=judge or _judge(),
        generator_model="model-a",
        judge_model="model-b",
        generated_at="2026-07-26T00:00:00+00:00",
    )
    kwargs.update(overrides)
    return generate_candidates(**kwargs)


class TestOneCandidatePerRecord:
    def test_three_candidates_become_three_records(self):
        outcome = _run(["言い換えA。", "言い換えB。", "言い換えC。"])
        assert len(outcome.records) == 3

    def test_k_limits_candidate_count_not_bundles(self):
        outcome = _run([f"言い換え{i}。" for i in range(10)], k=4)
        assert len(outcome.records) == 4

    def test_no_record_has_embedded_newline(self):
        outcome = _run(["言い換えA。", "言い換えB。"])
        for record in outcome.records:
            assert "\n" not in record.paraphrase

    def test_each_candidate_is_judged_independently(self):
        judge = _judge()
        _run(["言い換えA。", "言い換えB。", "言い換えC。"], judge=judge)
        assert len(judge.calls) == 3  # type: ignore[attr-defined]
        assert len(set(judge.calls)) == 3  # type: ignore[attr-defined]

    def test_candidate_indices_are_sequential(self):
        outcome = _run(["A。", "B。", "C。"])
        assert [r.candidate_index for r in outcome.records] == [0, 1, 2]


class TestFailClosed:
    def test_malformed_generator_output_yields_no_records(self):
        outcome = _run([])
        outcome = generate_candidates(
            source_example_id="e",
            original=ORIGINAL,
            gold_jir=GOLD,
            source_dataset="d",
            source_split="train",
            persona="keigo",
            k=3,
            generator=lambda messages: "これはJSONではない",
            judge=_judge(),
            generator_model="model-a",
            judge_model="model-b",
        )
        assert outcome.generator_malformed
        assert outcome.records == ()
        assert outcome.generator_error

    def test_malformed_judge_output_is_not_accepted(self):
        outcome = _run(["言い換えA。"], judge=lambda messages: "判定できません")
        record = outcome.records[0]
        assert record.judge_verdict == "REJECT"
        assert record.corpus_tier is not CorpusTier.TRAIN

    def test_judge_reject_lands_in_probe(self):
        outcome = _run(["言い換えA。"], judge=_judge(verdict="REJECT"))
        assert outcome.records[0].corpus_tier is CorpusTier.PROBE

    def test_mechanically_failed_candidate_skips_judge(self):
        judge = _judge()
        # 否定を導入した候補は機械的検査で落ちる → judge を呼ばない
        outcome = _run(["佐藤は報告書を提出していない。"], judge=judge)
        assert judge.calls == []  # type: ignore[attr-defined]
        assert outcome.records[0].corpus_tier is CorpusTier.QUARANTINE

    def test_duplicate_candidates_are_collapsed(self):
        outcome = _run(["言い換えA。", "言い換えA。 ", "言い換えB。"])
        assert len(outcome.records) == 2

    def test_copy_of_original_is_dropped(self):
        outcome = _run([ORIGINAL, "言い換えA。"])
        assert [r.paraphrase for r in outcome.records] == ["言い換えA。"]


class TestProvenance:
    def test_prompt_versions_are_recorded(self):
        record = _run(["言い換えA。"]).records[0]
        assert record.generator_prompt_version == GENERATOR_PROMPT_VERSION
        assert record.judge_prompt_version == JUDGE_PROMPT_VERSION

    def test_no_missing_provenance_on_clean_run(self):
        record = _run(["言い換えA。"]).records[0]
        assert record.missing_provenance() == ()

    def test_clean_candidate_reaches_train_with_independent_judge(self):
        record = _run(["言い換えA。"]).records[0]
        assert record.corpus_tier is CorpusTier.TRAIN
        assert record.review_status.value == "approved"
        assert record.review_method == "independent_model:model-b"

    def test_same_model_cannot_reach_train(self):
        outcome = _run(
            ["言い換えA。"], generator_model="deepseek-v4-pro", judge_model="deepseek-v4-pro"
        )
        assert outcome.records[0].corpus_tier is CorpusTier.PROBE

    def test_root_example_id_defaults_to_source(self):
        record = _run(["言い換えA。"]).records[0]
        assert record.root_example_id == "dev-l0-e-001"

    def test_root_example_id_can_be_inherited(self):
        record = _run(["言い換えA。"], root_example_id="root-1").records[0]
        assert record.root_example_id == "root-1"

    def test_held_out_split_never_trains(self):
        record = _run(["言い換えA。"], source_split="dev_eval").records[0]
        assert record.corpus_tier is CorpusTier.DEV_EVAL


class TestJudgeParsing:
    def test_plain_json(self):
        v = parse_judge_verdict('{"verdict":"ACCEPT","reason":"ok","confidence":0.8}')
        assert v.verdict == "ACCEPT"
        assert v.confidence == 0.8
        assert not v.malformed

    def test_fenced_json(self):
        v = parse_judge_verdict('```json\n{"verdict":"REJECT","reason":"x"}\n```')
        assert v.verdict == "REJECT"

    def test_lowercase_verdict_normalized(self):
        assert parse_judge_verdict('{"verdict":"accept"}').verdict == "ACCEPT"

    def test_malformed_is_reject(self):
        v = parse_judge_verdict("わかりません")
        assert v.verdict == "REJECT"
        assert v.malformed

    def test_missing_verdict_is_reject(self):
        v = parse_judge_verdict('{"reason":"x"}')
        assert v.verdict == "REJECT"
        assert v.malformed

    def test_bad_confidence_defaults_to_zero(self):
        assert parse_judge_verdict('{"verdict":"ACCEPT","confidence":"high"}').confidence == 0.0


class TestOffline:
    def test_no_network_module_is_used(self):
        """完了条件7: このパイプラインは caller 注入のみで動く。"""
        import inspect

        from kotowake.v2.corpus import factory

        source = inspect.getsource(factory)
        for forbidden in ("urllib", "requests", "http.client", "socket"):
            assert forbidden not in source
