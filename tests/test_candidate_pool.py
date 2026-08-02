"""候補集合が評価対象の gold を見ないことを、構造で固定する。

照合器が未知述語を選べるのは候補集合を差し替えられるからだが、
その候補を gold から作れば、答えを渡してから選ばせているだけになる。
前身の `repair.candidate_pool_from` は呼び出し側が何を渡すかを
制約していなかった。
"""

import json

import pytest

from kotowake.models.candidate_pool import (
    GoldLeakError,
    build_lexicon,
    candidate_pool,
    morphological_candidates,
    predicates_in,
)


class TestLexiconRefusesEvaluationCorpora:
    @pytest.mark.parametrize(
        "name",
        [
            "v2_corpus_dev.jsonl",
            "v2_corpus_dev_tierfix_v3.jsonl",
            "v2_corpus_dev_tierfix_v4.jsonl",
            "v2_eval_phaseA.jsonl",
            "something_frozen.jsonl",
            "held_out_test.jsonl",
        ],
    )
    def test_it_refuses(self, tmp_path, name):
        path = tmp_path / name
        path.write_text("", encoding="utf-8")
        with pytest.raises(GoldLeakError):
            build_lexicon([path])

    def test_it_accepts_a_training_corpus(self, tmp_path):
        path = tmp_path / "v2_corpus_train.jsonl"
        path.write_text(
            json.dumps(
                {
                    "target_jir": "事実 F1: 確認する(主体=前田) = 真",
                    # 役割は中身から判定される。名前ではない。
                    "metadata": {"corpus_tier": "train"},
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        assert build_lexicon([path]) == ("確認する",)

    def test_a_corpus_without_role_metadata_is_refused(self, tmp_path):
        # 役割を確認できないものは通さない（fail-closed）。
        path = tmp_path / "v2_corpus_train.jsonl"
        path.write_text(
            json.dumps({"target_jir": "事実 F1: 確認する() = 真"}, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(GoldLeakError):
            build_lexicon([path])

    def test_calibration_is_refused_despite_a_harmless_name(self, tmp_path):
        # 監査が指摘した穴。名前に dev/frozen/eval/test を含まない。
        path = tmp_path / "calibration.v2.jsonl"
        path.write_text(
            json.dumps(
                {
                    "target_jir": "事実 F1: 点検する(主体=検査担当1237) = 真",
                    "metadata": {
                        "corpus_tier": "evaluation_only",
                        "eval_split": "calibration",
                    },
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(GoldLeakError, match="学習・語彙構築に使うことはできない"):
            build_lexicon([path])


class TestMorphologicalCandidates:
    def test_a_compound_noun_becomes_one_candidate(self):
        # 「人員」「配置」「済」は別トークンだが、述語としては一語。
        out = morphological_candidates("今は人員配置済だ。")
        assert "人員配置済" in out

    def test_a_trailing_subsequence_is_offered_too(self):
        out = morphological_candidates("安全管理表を確認した。")
        assert "安全管理表" in out

    def test_single_characters_are_dropped(self):
        for candidate in morphological_candidates("在庫が尽きた。"):
            assert len(candidate) > 1


class TestPoolComposition:
    RULE_JIR = "規則 R1: もし 尽きる(主体=在庫) = 真 ならば 案内する(対象=代替品) = 真"

    def test_the_rule_layer_output_comes_first(self):
        pool = candidate_pool(self.RULE_JIR, "在庫が尽きたら代替品を案内する。", ("確認する",))
        assert pool[0] == "尽きる"

    def test_the_lexicon_is_included(self):
        pool = candidate_pool(self.RULE_JIR, "在庫が尽きたら代替品を案内する。", ("在庫切れ",))
        assert "在庫切れ" in pool

    def test_duplicates_collapse(self):
        pool = candidate_pool(self.RULE_JIR, "在庫が尽きた。", ("尽きる", "尽きる"))
        assert pool.count("尽きる") == 1

    def test_variables_never_enter_the_pool(self):
        jir = "規則 R1: もし 会員(主体=?X) = 真 ならば 割引(主体=?X) = 真"
        assert "?X" not in candidate_pool(jir, "会員なら割引する。")

    def test_predicates_in_ignores_variables(self):
        jir = "規則 R1: もし 会員(主体=?X) = 真 ならば 割引(主体=?X) = 真"
        assert predicates_in(jir) == ["会員", "割引"]
