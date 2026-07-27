"""P4-090B: 由来契約と決定的IDのテスト。

決定性の要求（AGENTS.md §19.4B）:
  candidate_id / ast_family_id はプロセス再実行と JSON キー順序に対して安定。
"""

import json
import subprocess
import sys

import pytest

from kotowake.v2.corpus.provenance import (
    SCHEMA_VERSION,
    CandidateRecord,
    CorpusTier,
    MechanicalChecks,
    ReviewStatus,
    ast_family_id,
    candidate_id,
    normalize_text,
)

GOLD = "事実 F1: 提出する(主体=佐藤, 対象=報告書) = 真"


def _record(**overrides) -> CandidateRecord:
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
        mechanical_checks=MechanicalChecks(
            single_line=True, non_empty=True, differs_from_original=True
        ),
        judge_verdict="ACCEPT",
    )
    base.update(overrides)
    return CandidateRecord(**base).with_computed_ids()


class TestNormalize:
    def test_nfkc_and_whitespace(self):
        assert normalize_text("ＡＢＣ　 １２") == normalize_text("ABC 12")

    def test_collapses_internal_whitespace(self):
        assert normalize_text("a  b\t c") == "a b c"


class TestCandidateId:
    def test_deterministic_within_process(self):
        a = _record().candidate_id
        b = _record().candidate_id
        assert a == b
        assert a.startswith("cand-")

    def test_changes_with_paraphrase(self):
        assert _record().candidate_id != _record(paraphrase="別の言い換え。").candidate_id

    def test_changes_with_candidate_index(self):
        assert _record().candidate_id != _record(candidate_index=1).candidate_id

    def test_insensitive_to_surface_whitespace(self):
        # 正規化してからハッシュするので、全角空白の差では変わらない
        assert _record().candidate_id == _record(
            paraphrase="報告書は佐藤が提出しました。 "
        ).candidate_id


class TestAstFamilyId:
    def test_deterministic(self):
        assert ast_family_id(GOLD) == ast_family_id(GOLD)
        assert ast_family_id(GOLD).startswith("fam-")

    def test_ignores_statement_ids(self):
        renamed = GOLD.replace("F1", "F99")
        assert ast_family_id(GOLD) == ast_family_id(renamed)

    def test_ignores_argument_order(self):
        reordered = "事実 F1: 提出する(対象=報告書, 主体=佐藤) = 真"
        assert ast_family_id(GOLD) == ast_family_id(reordered)

    def test_distinguishes_different_content(self):
        other = "事実 F1: 提出する(主体=鈴木, 対象=報告書) = 真"
        assert ast_family_id(GOLD) != ast_family_id(other)

    def test_distinguishes_truth_value(self):
        negated = "事実 F1: 提出する(主体=佐藤, 対象=報告書) = 偽"
        assert ast_family_id(GOLD) != ast_family_id(negated)

    def test_priority_reference_is_id_independent(self):
        a = (
            "規則 R1: もし 仕様変更()=偽 ならば 納期短縮(可能)=真\n"
            "例外 R2: もし 遅延(対象=部品)=真 ならば 納期短縮(可能)=偽\n"
            "優先: R2 > R1"
        )
        b = (
            "規則 RA: もし 仕様変更()=偽 ならば 納期短縮(可能)=真\n"
            "例外 RB: もし 遅延(対象=部品)=真 ならば 納期短縮(可能)=偽\n"
            "優先: RB > RA"
        )
        assert ast_family_id(a) == ast_family_id(b)

    def test_unparseable_jir_fails_closed(self):
        assert ast_family_id("これはJIRではない") == ""
        assert ast_family_id("") == ""


class TestDeterminismAcrossProcesses:
    """PYTHONHASHSEED を変えた別プロセスでも同じIDが出ること。

    組込み hash() は文字列に対しプロセスごとにランダム化される。
    ID計算にそれを使っていたらこのテストが落ちる。
    """

    def _run(self, seed: str) -> dict:
        code = (
            "import json;"
            "from kotowake.v2.corpus.provenance import candidate_id, ast_family_id;"
            "print(json.dumps({"
            "'cand': candidate_id(source_example_id='e1', original='原文', "
            "paraphrase='言い換え', persona='keigo', generator_model='m', "
            "generator_prompt_version='v1', candidate_index=0),"
            f"'fam': ast_family_id({GOLD!r})"
            "}))"
        )
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin"},
            check=True,
        )
        return json.loads(out.stdout)

    def test_stable_across_hash_seeds(self):
        assert self._run("0") == self._run("12345")


class TestSchemaValidation:
    def test_valid_record_has_no_problems(self):
        assert _record().validate() == ()

    def test_newline_in_paraphrase_is_invalid(self):
        problems = _record(paraphrase="一行目\n二行目").validate()
        assert "paraphrase_contains_newline" in problems

    def test_carriage_return_is_invalid(self):
        problems = _record(paraphrase="一行目\r二行目").validate()
        assert "paraphrase_contains_newline" in problems

    def test_empty_paraphrase_is_invalid(self):
        assert "paraphrase_empty" in _record(paraphrase="   ").validate()

    def test_copy_of_original_is_invalid(self):
        problems = _record(paraphrase="佐藤が報告書を提出した。").validate()
        assert "paraphrase_equals_original" in problems

    def test_missing_provenance_is_reported(self):
        problems = _record(generator_model="").validate()
        assert any(p.startswith("missing_provenance:generator_model") for p in problems)

    def test_schema_version_mismatch(self):
        record = CandidateRecord(
            source_example_id="e", original="a", paraphrase="b", gold_jir=GOLD,
            schema_version="old.v0",
        )
        assert any(p.startswith("schema_version_mismatch") for p in record.validate())


class TestSameModelDetection:
    def test_detects_same_model(self):
        assert _record(generator_model="m", judge_model="m").same_model_generator_and_judge

    def test_different_models(self):
        assert not _record().same_model_generator_and_judge

    def test_empty_model_is_not_same(self):
        assert not _record(generator_model="", judge_model="").same_model_generator_and_judge


class TestRoundTrip:
    def test_jsonable_roundtrip(self):
        original = _record(
            review_status=ReviewStatus.APPROVED,
            review_method="human:spot-check",
            corpus_tier=CorpusTier.PROBE,
        )
        restored = CandidateRecord.from_jsonable(original.to_jsonable())
        assert restored == original

    def test_all_required_fields_present_in_json(self):
        payload = _record().to_jsonable()
        for name in CandidateRecord.REQUIRED_FIELDS:
            assert name in payload
        # §19.4B が列挙する全フィールドが載っていること
        for name in (
            "persona", "candidate_index", "judge_verdict", "judge_confidence",
            "judge_reason", "mechanical_checks", "review_status", "review_method",
            "review_notes", "corpus_tier",
        ):
            assert name in payload

    def test_schema_version_is_pinned(self):
        assert _record().schema_version == SCHEMA_VERSION
