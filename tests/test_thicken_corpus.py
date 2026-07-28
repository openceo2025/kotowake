"""厚み生成が、正しい日本語と学習信号を持つデータを作ることを固定する。

生成データの存在理由は delta（規則層の出力と gold の差）である。
規則層が既に gold を出せる例は学習信号を持たないので、
delta がある割合を検査する。
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from thicken_corpus import (  # noqa: E402
    PREDICATE_PAIRS,
    _attach_condition,
    build_examples,
    make_record,
)

from kotowake.evaluation.v2 import evaluate_jir_prediction  # noqa: E402
from kotowake.nlp.converter import natural_to_jir  # noqa: E402


class TestConditionAttachment:
    """条件標識を活用形に正しく付ける。"""

    def test_tara_does_not_stack_on_ta_form(self):
        # 「揃ったたら」は非文。た を落としてから付ける。
        assert _attach_condition("揃った", "たら") == "揃ったら"
        assert _attach_condition("尽きた", "たら") == "尽きたら"
        assert _attach_condition("基準を超えた", "たら") == "基準を超えたら"

    def test_non_ta_form_avoids_tara(self):
        assert _attach_condition("終わっていない", "たら") == "終わっていないときは"

    @pytest.mark.parametrize("form", ["ときは", "場合は", "なら"])
    def test_other_forms_attach_directly(self, form):
        assert _attach_condition("揃った", form) == "揃った" + form


class TestGeneratedData:
    def test_every_family_is_distinct(self):
        rows = build_examples()
        golds = {gold for _o, _p, gold, _persona in rows}
        assert len(golds) == len(rows), "同じ gold が二度出ている"

    def test_paraphrase_differs_from_original(self):
        for original, paraphrase, _gold, _persona in build_examples():
            assert paraphrase != original

    def test_records_pass_mechanical_checks(self):
        for index, (o, p, g, persona) in enumerate(build_examples()):
            record = make_record(o, p, g, persona, index)
            assert record.mechanical_checks.ok, (
                f"{o} -> {p} が機械チェックに落ちる: "
                f"{record.mechanical_checks.failures}"
            )

    def test_most_examples_carry_a_delta(self):
        # 規則層が既に gold を出せる例は学習信号がない。
        # 完全一致を求めるのは行き過ぎだが、大半は delta を持つべき。
        rows = build_examples()
        with_delta = 0
        for original, _p, gold, _persona in rows:
            predicted = natural_to_jir(original)
            if not evaluate_jir_prediction(gold, predicted).content_match:
                with_delta += 1
        assert with_delta >= len(rows) * 0.9, (
            f"delta を持つ例が {with_delta}/{len(rows)} しかない。"
            "規則層が解けるものを生成しても学習信号にならない。"
        )


class TestSeedTableHygiene:
    def test_no_duplicate_gold_nouns(self):
        nouns = [noun for _s, _i, noun, _l in PREDICATE_PAIRS]
        assert len(nouns) == len(set(nouns)), "同じ複合状態名詞が二度ある"

    def test_gold_noun_is_not_constructible_from_the_verb(self):
        # 動詞そのものが gold 名詞に含まれていたら、規則層が作れてしまい
        # 同義語の残差にならない。
        from kotowake.v2.corpus.goldcheck import is_constructible

        trivial = [
            (subject, inflected, noun)
            for subject, inflected, noun, _lemma in PREDICATE_PAIRS
            if is_constructible(noun, f"{subject}が{inflected}")
        ]
        assert len(trivial) <= len(PREDICATE_PAIRS) * 0.35, (
            f"規則層が作れる gold が多すぎる: {trivial[:5]}"
        )
