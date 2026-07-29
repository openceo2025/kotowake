"""厚み生成が、正しい日本語と学習信号を持つデータを作ることを固定する。

生成データの存在理由は delta（規則層の出力と gold の差）である。
規則層が既に gold を出せる例は学習信号を持たないので、
delta がある割合を検査する。

v2 では、独立 judge（gpt-5）が v1 の 58 件中 7 件を落とした理由を
一つずつテストにしてある。生成器のバグは生成器が自分で捕まえる。
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from thicken_corpus import (  # noqa: E402
    DOMAINS,
    _attach_condition,
    build_examples,
    make_record,
    self_check,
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


class TestGrammar:
    """v1 は「議決が経られた」「定員が超えた」という非文を出した。

    どちらも「を」を取る動詞に「が」を付けていた。助詞をデータに
    持たせることで、組み立て側が間違えられないようにしてある。
    """

    def test_particles_are_declared_not_assumed(self):
        for domain in DOMAINS:
            for condition in domain.conditions:
                assert condition.particle in ("が", "を"), (
                    f"{domain.name}: {condition.subject} の助詞が "
                    f"{condition.particle!r}"
                )

    def test_the_two_v1_failures_are_gone(self):
        joined = "\n".join(o for o, _p, _g, _persona in build_examples())
        assert "議決が経" not in joined, "「議決が経られた」は非文"
        assert "定員が超え" not in joined, "「定員が超えた」は非文"
        # 「定員を超えた」は正しい形として残してある。
        # （「議決を経た」の方は文法ではなく gold の側の理由で外した。
        #   経ることと成立することは同じでない。TestGoldAddsNothing 参照）
        assert "定員を超え" in joined, "正しい形が入っていない"

    def test_no_sentence_ends_on_a_bare_formal_noun(self):
        # v1 の split_join は「〜場合。」で切っていた。文ではない。
        for _o, paraphrase, _g, _persona in build_examples():
            for sentence in paraphrase.split("。"):
                assert not sentence.endswith("場合"), f"非文: {paraphrase}"


class TestLogicalForce:
    """言い換えは論理の強さを変えてはならない。

    v2 の scramble は「代替品を案内するのは、在庫が尽きた場合である」を
    語順違いのつもりで出し、独立 judge に 23/23 全件落とされた。
    分裂文は焦点化された条件を**必要条件**として主張するが、
    原文の規則は**十分条件**である。別の命題になる。

    機械チェックでは捕まらない。内容語は全部残っており、
    変わったのは構造だけだからである。
    """

    def test_no_paraphrase_is_a_cleft(self):
        for original, paraphrase, _g, _persona in build_examples():
            assert "のは、" not in paraphrase, (
                f"分裂文になっている（必要条件に変わる）: {paraphrase}"
            )
            assert not paraphrase.endswith("である。") or "場合である" not in paraphrase, (
                f"分裂文になっている: {paraphrase}"
            )

    def test_the_condition_still_precedes_the_consequence(self):
        # 条件文の条件と結論は入れ替えられない。入れ替えれば分裂文になる。
        # CLAUDE.md §2.2 の「語順の自由」は項の語順の話であって、
        # 条件節と主節の順序の話ではない。
        for domain in DOMAINS:
            for condition in domain.conditions:
                for consequence in domain.consequences:
                    for _o, paraphrase, _g, _persona in build_examples():
                        if consequence.text in paraphrase and condition.subject in paraphrase:
                            assert paraphrase.index(condition.subject) < paraphrase.index(
                                consequence.text
                            ), f"結論が条件より前に出ている: {paraphrase}"
                            break


class TestGoldAddsNothing:
    """gold は本文に無い評価を足してはならない。

    「菌数が規定を下回った」を 菌数適合 にしていた。「下回った」は
    事実の記述であって「適合」は評価である（gpt-5 の指摘）。
    """

    def test_evaluative_nominalisations_need_an_evaluative_source(self):
        # 「適合」を名乗る gold は、動詞側も適合を言っていること。
        evaluative = ("適合", "合格", "成立", "可決")
        for domain in DOMAINS:
            for condition in domain.conditions:
                noun = condition.gold_atom.split("(")[0]
                if not any(word in noun for word in evaluative):
                    continue
                assert condition.lemma in ("満たす", "通る", "収まる"), (
                    f"{noun} は評価だが、動詞 {condition.lemma} は"
                    "評価を言っていない。本文に無い判断を足している"
                )


class TestRoles:
    """v1 は 就く(相手=実務)。実務は人ではないので 相手 は誤り。"""

    def test_inanimate_goals_are_not_recipients(self):
        for domain in DOMAINS:
            for consequence in domain.consequences:
                if "就く" in consequence.atom:
                    assert "相手=" not in consequence.atom, consequence.atom


class TestNominalisation:
    """v1 の 基準内() は「何が基準内なのか」を落としていた。"""

    def test_the_measured_subject_survives_nominalisation(self):
        for domain in DOMAINS:
            for condition in domain.conditions:
                if condition.subject == "測定値":
                    assert "対象=測定値" in condition.gold_atom, condition.gold_atom


class TestPairing:
    """v1 は index % で条件と結論を組み、意味の通らない文を作っていた。

    「霜が降りた場合は奨学金を増額する」のような文が 31/51 あった。
    """

    def test_domains_stay_small_enough_for_a_safe_cross_product(self):
        # 領域が大きすぎると総当たりが破綻する
        # （分野を揃えても「荷物が着いたら代替品を案内する」が出る）。
        for domain in DOMAINS:
            assert len(domain.conditions) <= 4, (
                f"{domain.name} の条件が {len(domain.conditions)} 件。極性で割ること"
            )
            assert len(domain.consequences) <= 3, (
                f"{domain.name} の結論が {len(domain.consequences)} 件"
            )

    def test_every_consequence_belongs_to_some_domain(self):
        allowed = {
            consequence.text
            for domain in DOMAINS
            for consequence in domain.consequences
        }
        for original, _p, _g, _persona in build_examples():
            assert any(text in original for text in allowed), original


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

    def test_the_generator_checks_itself_before_emitting(self):
        records = [
            make_record(o, p, g, persona, i)
            for i, (o, p, g, persona) in enumerate(build_examples())
        ]
        assert not self_check(records)

    def test_most_examples_carry_a_delta(self):
        # 規則層が既に gold を出せる例は学習信号がない。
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
    def test_no_duplicate_gold_atoms(self):
        atoms = [c.gold_atom for d in DOMAINS for c in d.conditions]
        assert len(atoms) == len(set(atoms)), "同じ条件アトムが二度ある"

    def test_gold_noun_is_not_constructible_from_the_verb(self):
        # 動詞そのものが gold 名詞に含まれていたら、規則層が作れてしまい
        # 同義語の残差にならない。
        from kotowake.v2.corpus.goldcheck import is_constructible

        conditions = [c for d in DOMAINS for c in d.conditions]
        trivial = [
            c.gold_atom
            for c in conditions
            if is_constructible(
                c.gold_atom.split("(")[0], f"{c.subject}{c.particle}{c.inflected}"
            )
        ]
        assert len(trivial) <= len(conditions) * 0.35, (
            f"規則層が作れる gold が多すぎる: {trivial[:5]}"
        )
