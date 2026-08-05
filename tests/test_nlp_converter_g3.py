"""G3: 規則ブリッジの系統的バグ修正を回帰テストとして固定する。

これらは dev_tune の失敗分析から見つかった構造的な誤りであり、
語彙の暗記ではなく文法規則の修正である。凍結セットは参照していない。
"""

import pytest

from kotowake.nlp.converter import natural_to_jir


def jir(text: str) -> str:
    return natural_to_jir(text)


class TestObjectNotGluedIntoPredicate:
    """目的語を述語名へ融合しない。

    従来は「製品Xを出荷できる」→ 製品X出荷(可能) と、目的語まで述語名に
    連結していた。役割は役割として立てる。
    """

    def test_dekiru_keeps_object_as_role(self):
        assert jir("製品Xを出荷できる。") == "事実 F1: 出荷(対象=製品X, 可能) = 真"

    def test_kanou_keeps_object_as_role(self):
        # 様相は裸トークン。述語名に埋め込まない（注釈契約 v1 R2）。
        assert jir("監視ツールを利用可能。") == "事実 F1: 利用(対象=監視ツール, 可能) = 真"

    def test_multiple_roles_survive(self):
        result = jir("佐藤が報告書を提出できる。")
        assert "主体=佐藤" in result
        assert "対象=報告書" in result
        assert "可能" in result


class TestPassiveVoiceRoles:
    """受身文の格を読み替える。

    「AによりBが V された」では、A が動作主（主体）、B が被動作主（対象）。
    能動文の写像をそのまま当てると主体と対象が入れ替わる。
    """

    def test_ni_yori_is_agent(self):
        result = jir("原田により品質記録が作成された。")
        assert "主体=原田" in result, result
        assert "対象=品質記録" in result, result

    def test_active_voice_is_unchanged(self):
        result = jir("原田が品質記録を作成した。")
        assert "主体=原田" in result
        assert "対象=品質記録" in result


class TestStatePredicates:
    """名詞句で終わる状態文を 0 項述語として受ける。"""

    def test_topic_prefixed_state(self):
        # 「今は」はトピックであって主体ではない
        assert jir("今は人員配置済だ。") == "事実 F1: 人員配置済() = 真"

    def test_negated_state(self):
        assert jir("今回は承認済がない。") == "事実 F1: 承認済() = 偽"

    def test_copula_is_not_existential(self):
        # 「Nである」は存在動詞ではない。有る() にしない。
        assert jir("検証完了である。") == "事実 F1: 検証完了() = 真"

    def test_suffix_is_kept_in_predicate_name(self):
        # 「済」は接尾辞だが述語名の一部。落とすと別の命題になる。
        result = jir("リスク評価済であれば認証基盤を導入する。")
        assert "リスク評価済()" in result, result


class TestConditionFromNounPhrase:
    """「Nの場合は」の「の」を述語にしない。"""

    def test_no_baai_condition(self):
        result = jir("人員配置済の場合は監視ツールを利用可能。")
        assert "もし 人員配置済() = 真" in result, result
        assert "の()" not in result

    def test_conclusion_survives(self):
        result = jir("承認済の場合はクラウドストレージを利用可能。")
        assert "利用(対象=クラウドストレージ, 可能)" in result, result


class TestQueryAtomAlignment:
    """質問アトムを文書内の既存アトムへ揃える。

    規則が立てたアトムと質問が同じものを指さなければ、論理層で照合できない。
    可能様相の表記揺れの吸収のみで、意味は変えない。
    """

    def test_query_matches_rule_conclusion(self):
        # 質問文の表層は「利用できるか」。規則が立てた 利用(…, 可能) を指す。
        result = jir("人員配置済の場合は監視ツールを利用可能。監視ツールを利用できるか？")
        assert "利用(対象=監視ツール, 可能) = ?" in result, result
        assert "利用可能(対象=監視ツール)" not in result

    def test_no_alignment_when_already_consistent(self):
        result = jir("承認済がなければ製品Xを出荷できる。製品Xを出荷できるか？")
        assert "出荷(対象=製品X, 可能)" in result

    def test_alignment_does_not_invent_atoms(self):
        # 既存アトムに同義形が無ければ書き換えない
        result = jir("佐藤が報告書を提出した。鈴木は書類を承認したか？")
        assert "承認(主体=鈴木, 対象=書類)" in result


class TestPossibilityForm:
    """「可能」は常に裸トークン（注釈契約 v1 R2）。

    以前は引数の有無で形を変えていた（引数ありは融合形 208件 / 様相形 64件、
    という dev の実測に合わせていた）。**多数派に合わせただけで、
    意味の根拠が無かった。** 融合形は「利用」と「利用可能」を無関係な
    二つの述語にし、同じ基底命題の可能形と平叙形の関係を表現できなくする。
    CLAUDE.md §2.5 が様相をアトム同一性の一部と定めているので、形は一つに絞る。
    """

    def test_no_argument_uses_modality(self):
        result = jir("仕様変更がなければ納期短縮は可能。")
        assert "納期短縮(可能)" in result, result
        assert "納期短縮可能()" not in result

    def test_with_argument_also_uses_modality(self):
        result = jir("人員配置済の場合は監視ツールを利用可能。")
        assert "利用(対象=監視ツール, 可能)" in result, result
        assert "利用可能(" not in result

    def test_dekiru_always_uses_modality(self):
        # 原文が「できる」の例は dev 全 21 件が例外なく様相形
        assert jir("製品Xを出荷できる。") == "事実 F1: 出荷(対象=製品X, 可能) = 真"


class TestClassRuleGeneralisation:
    """0項条件の規則を、文書内の証拠があるときだけ変数規則へ一般化する。

    語彙辞書は使わない。判断材料は同一文書内の事実の格だけである。
    """

    def test_socrates(self):
        result = jir("人間なら死ぬ。ソクラテスは人間である。")
        assert "もし 人間(主体=?X) = 真 ならば 死ぬ(主体=?X) = 真" in result, result
        assert "人間(主体=ソクラテス)" in result, result

    def test_copula_topic_becomes_subject(self):
        assert "人間(主体=ソクラテス)" in jir("ソクラテスは人間である。")

    def test_state_predicate_keeps_zero_arity(self):
        # 「済」で終わる状態述語はトピックを主体にしない（時点トピック対策）
        assert jir("今は人員配置済だ。") == "事実 F1: 人員配置済() = 真"

    def test_no_generalisation_without_evidence(self):
        # 事実側に 主体= を取る同名述語が無ければ全称化しない
        result = jir("雨が降るならば試合を中止する。")
        assert "?X" not in result, result

    def test_modality_is_preserved_when_generalising(self):
        result = jir("社員なら入室可能。太郎は社員である。")
        assert "?X" in result, result
        assert "社員(主体=太郎)" in result, result


class TestGenericTopicBecomesRule:
    """「は」の総称文をデフォルト規則へ昇格する（CLAUDE.md §2.2）。

    「鳥は飛ぶ」は全称ではなく例外を許す規則である、という設計の中核。
    条件文（「〜なら」）ではなくトピック文で書かれた総称を規則にする。
    """

    def test_generic_topic_becomes_a_variable_rule(self):
        result = jir("人は皆いつか死ぬ。ソクラテスは人である。")
        assert "もし 人(主体=?X) = 真 ならば 死ぬ(主体=?X) = 真" in result, result
        # クラス所属の事実は事実として残る
        assert "人(主体=ソクラテス)" in result, result

    def test_other_roles_are_preserved(self):
        result = jir("正社員は福利厚生を受けられる。田中は正社員である。")
        assert "正社員(主体=?X)" in result, result
        assert "対象=福利厚生" in result, result

    def test_no_promotion_without_class_evidence(self):
        # 主体値がクラス述語として現れていなければ昇格しない
        result = jir("佐藤は報告書を提出した。")
        assert "?X" not in result, result
        assert result.startswith("事実 ")

    def test_class_membership_fact_is_not_promoted(self):
        result = jir("人は死ぬ。ソクラテスは人である。")
        # 人(主体=ソクラテス) 自体は規則にならない
        assert "もし ソクラテス" not in result, result

    def test_state_predicate_is_untouched(self):
        assert jir("今は人員配置済だ。") == "事実 F1: 人員配置済() = 真"


class TestCoordinatedMembership:
    """「AとBは Nである」を所属事実の列へ展開する。

    L4（量化）と L5（閉世界）の例はほぼ全てこの形で領域を宣言してから始まる。
    最後の一つしか拾わないと、量化や閉世界の範囲が壊れる。
    """

    def test_two_members(self):
        assert jir("太郎と花子は人である。") == (
            "事実 F1: 人(主体=太郎) = 真\n事実 F2: 人(主体=花子) = 真"
        )

    def test_three_members(self):
        result = jir("太郎と花子と次郎は候補者である。")
        assert result.count("候補者(主体=") == 3, result
        for name in ("太郎", "花子", "次郎"):
            assert f"候補者(主体={name})" in result

    def test_following_sentences_still_parse(self):
        result = jir("太郎と花子は人である。太郎は書類を提出した。")
        assert "提出(主体=太郎, 対象=書類)" in result, result

    def test_single_subject_is_untouched(self):
        assert jir("佐藤は報告書を提出した。") == (
            "事実 F1: 提出(主体=佐藤, 対象=報告書) = 真"
        )


class TestQuantifiedQuery:
    """量化トリガを含む質問を 量化 文へ変える（L4）。

    領域は文書が宣言した所属述語から取る。宣言が無ければ量化しない
    （範囲の無い量化は論理層で評価できない）。
    """

    def test_existential(self):
        result = jir("太郎と花子は人である。太郎は書類を提出した。誰かが書類を提出したか？")
        assert "存在 ?X in 人: 提出(主体=?X, 対象=書類) = 真" in result, result

    def test_universal(self):
        result = jir("太郎と花子は人である。太郎は書類を提出した。全員が書類を提出したか？")
        assert "全称 ?X in 人: 提出(主体=?X, 対象=書類) = 真" in result, result

    def test_domain_comes_from_the_document(self):
        result = jir(
            "太郎と花子と次郎は候補者である。太郎は書類を提出した。"
            "候補者のうち誰かが書類を提出したか？"
        )
        assert "in 候補者:" in result, result

    def test_no_quantification_without_a_domain(self):
        # 領域宣言が無ければ通常の質問のまま
        result = jir("佐藤は報告書を提出した。誰かが報告書を提出したか？")
        assert "量化" not in result, result

    def test_plain_question_is_untouched(self):
        result = jir("佐藤は報告書を提出した。佐藤は報告書を提出したか？")
        assert result.endswith("= ?")
        assert "量化" not in result


class TestNoRegressionOnPhaseB:
    """Phase B で通っていた文型を壊していないこと。"""

    def test_simple_fact(self):
        # 引数は役割名の辞書順で出力される
        assert jir("太郎が花子に本を渡した。") == (
            "事実 F1: 渡す(主体=太郎, 対象=本, 相手=花子) = 真"
        )

    def test_negation(self):
        assert "= 偽" in jir("太郎が花子に本を渡したわけではない。")

    def test_not_necessarily_is_unknown(self):
        assert "= 不明" in jir("太郎が花子に本を渡したとは限らない。")

    def test_question(self):
        assert jir("佐藤は報告書を提出したか？").startswith("質問 ")
