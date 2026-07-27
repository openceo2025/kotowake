"""P4-090A: legacy バンドルの quarantine 移行テスト。

完了条件2: 6行の legacy バンドルは 6件の quarantine レコードになる。
6件の accepted にはならない。
"""

import json

import pytest

from kotowake.v2.corpus.gates import decide_tier
from kotowake.v2.corpus.migrate import (
    migrate_legacy_file,
    migrate_legacy_record,
    read_records,
    write_records,
)
from kotowake.v2.corpus.provenance import CorpusTier, ReviewStatus

ORIGINAL = "前田は安全管理表に目を通した。前田は安全管理表を確認したか？"
GOLD = "事実 F1: 目を通す(主体=前田, 対象=安全管理表) = 真"

SIX_LINES = [
    "前田は安全管理表に目を通したが、それが確認したことにあたるのか？",
    "安全管理表に前田は目を通したけれど、ちゃんと確認したんだろうか？",
    "前田は安全管理表を一読した。しかし、確認まではしていないのではないか？",
    "安全管理表を前田は見たけど、それで確認したと言える？",
    "前田は安全管理表に目を通していた。だが、本当に確認はしたのか？",
    "安全管理表を確認したのか、前田は？ただ、目を通しただけとも言えるが。",
]

LEGACY_BUNDLE = {
    "original": ORIGINAL,
    "gold_jir": GOLD,
    "paraphrase": "\n".join(SIX_LINES),
    "persona": "colloquial",
    "accepted": True,
    "judge_confidence": 1.0,
    "judge_reason": "バンドル全体として論理内容は保たれている",
}


def _migrate():
    return migrate_legacy_record(
        LEGACY_BUNDLE,
        source_dataset="data/paraphrase_factory/accepted.jsonl",
        source_split="",
        generator_model="deepseek-v4-pro",
        judge_model="deepseek-v4-pro",
        generated_at="2026-07-12T00:00:00+00:00",
        source_example_id="dev-l0-e-046",
    )


class TestBundleSplitting:
    def test_six_line_bundle_becomes_six_records(self):
        assert len(_migrate()) == 6

    def test_every_record_is_quarantine(self):
        assert all(r.corpus_tier is CorpusTier.QUARANTINE for r in _migrate())

    def test_no_record_is_accepted(self):
        # 旧 accepted=True を引き継がない
        for record in _migrate():
            assert record.judge_verdict == ""
            assert record.judge_confidence == 0.0

    def test_review_is_pending_with_recorded_reason(self):
        for record in _migrate():
            assert record.review_status is ReviewStatus.PENDING
            assert "legacy bundle" in record.review_notes

    def test_gate_keeps_them_out_of_train(self):
        for record in _migrate():
            assert decide_tier(record).tier is CorpusTier.QUARANTINE

    def test_each_record_is_single_line(self):
        for record in _migrate():
            assert "\n" not in record.paraphrase
            assert "\r" not in record.paraphrase

    def test_candidate_indices_are_sequential(self):
        assert [r.candidate_index for r in _migrate()] == [0, 1, 2, 3, 4, 5]

    def test_candidate_ids_are_unique_and_deterministic(self):
        first = [r.candidate_id for r in _migrate()]
        second = [r.candidate_id for r in _migrate()]
        assert first == second
        assert len(set(first)) == 6

    def test_provenance_is_propagated(self):
        for record in _migrate():
            assert record.source_example_id == "dev-l0-e-046"
            assert record.root_example_id == "dev-l0-e-046"
            assert record.ast_family_id.startswith("fam-")
            assert record.generator_model == "deepseek-v4-pro"
            assert record.source_dataset.endswith("accepted.jsonl")

    def test_meaning_shift_line_is_present_but_quarantined(self):
        # 行3 は残す（黙って消さない）。ただし train には決して入らない。
        records = _migrate()
        shifted = [r for r in records if "確認まではしていない" in r.paraphrase]
        assert len(shifted) == 1
        assert decide_tier(shifted[0]).tier is CorpusTier.QUARANTINE


class TestFallbackExampleId:
    def test_missing_id_is_derived_deterministically(self):
        a = migrate_legacy_record(LEGACY_BUNDLE, source_dataset="x")
        b = migrate_legacy_record(LEGACY_BUNDLE, source_dataset="x")
        assert a[0].source_example_id == b[0].source_example_id
        assert a[0].source_example_id.startswith("legacy-")


class TestFileIO:
    def test_roundtrip(self, tmp_path):
        legacy = tmp_path / "accepted.jsonl"
        legacy.write_text(
            json.dumps(LEGACY_BUNDLE, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        records = migrate_legacy_file(
            legacy, generator_model="m", judge_model="m", generated_at="t"
        )
        assert len(records) == 6

        out = tmp_path / "quarantine.jsonl"
        assert write_records(records, out) == 6

        # 1行1候補であること
        lines = out.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 6
        for line in lines:
            payload = json.loads(line)
            assert "\n" not in payload["paraphrase"]

        assert [r.candidate_id for r in read_records(out)] == [
            r.candidate_id for r in records
        ]

    def test_write_refuses_embedded_newline(self, tmp_path):
        from dataclasses import replace

        records = _migrate()
        bad = replace(records[0], paraphrase="A。\nB。")
        with pytest.raises(ValueError, match="newline"):
            write_records([bad], tmp_path / "bad.jsonl")

    def test_id_lookup_links_to_source_example(self, tmp_path):
        legacy = tmp_path / "accepted.jsonl"
        legacy.write_text(
            json.dumps(LEGACY_BUNDLE, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        records = migrate_legacy_file(legacy, id_lookup={ORIGINAL: "dev-l0-e-046"})
        assert all(r.source_example_id == "dev-l0-e-046" for r in records)
