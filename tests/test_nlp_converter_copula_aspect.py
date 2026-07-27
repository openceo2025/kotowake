"""コピュラの主体保持と、完了動詞の畳み込みを回帰テストとして固定する。

どちらも dev_v3 / 旧 dev_eval の失敗分析から見つかった文法上の欠落であり、
語彙の暗記ではない。凍結セットは参照していない。
"""

from kotowake.nlp.converter import natural_to_jir


def jir(text: str) -> str:
    return natural_to_jir(text)


class TestCopulaKeepsTopicAsSubject:
    """「AはBだ」は「AはBである」と同じく B(主体=A) になる。

    従来は文末が「である」なら主体が付き、「だ」なら 0 項述語になっていた。
    コピュラの語形で命題が変わるのは誤りである。
    """

    def test_da_keeps_subject(self):
        assert jir("クジラは哺乳類だ。") == "事実 F1: 哺乳類(主体=クジラ) = 真"

    def test_dearu_keeps_subject(self):
        assert jir("ソクラテスは人間である。") == "事実 F1: 人間(主体=ソクラテス) = 真"

    def test_da_and_dearu_agree(self):
        assert jir("緑屋は加盟店だ。") == jir("緑屋は加盟店である。")

    def test_state_suffix_topic_is_not_subject(self):
        # 「今」は時点であって主体ではない。接尾辞「済」がその印。
        assert "主体=今" not in jir("今は人員配置済だ。")


class TestGenericTopicBecomesRule:
    """クラス述語の証拠があるとき、総称文は変数規則へ昇格する（CLAUDE.md §2.2）。

    「クジラは哺乳類だ」が 哺乳類(主体=クジラ) になって初めて
    哺乳類 がクラス述語だと文書内で確定し、総称文の昇格が働く。
    """

    def test_generic_promoted_with_isa_evidence(self):
        result = jir("哺乳類は皆いずれ死ぬ。クジラは哺乳類だ。")
        assert "もし 哺乳類(主体=?X) = 真 ならば 死ぬ(主体=?X) = 真" in result
        assert "事実 F2: 哺乳類(主体=クジラ) = 真" in result

    def test_generic_with_object_role(self):
        result = jir("加盟店は月次報告を提出する。緑屋は加盟店だ。")
        assert (
            "もし 加盟店(主体=?X) = 真 ならば 提出する(主体=?X, 対象=月次報告) = 真"
            in result
        )

    def test_no_promotion_without_evidence(self):
        # クラス述語である証拠が文書内に無ければ昇格しない。
        assert jir("哺乳類は皆いずれ死ぬ。") == "事実 F1: 死ぬ(主体=哺乳類) = 真"


class TestFrameSettingTopicIsNotArgument:
    """副詞可能の名詞が主題に立つのは場面設定であって項ではない。

    語のリストは持たない。UniDic の小分類がこの区別を持っている。
    """

    def test_konkai_is_not_subject(self):
        assert jir("今回は納期短縮できるか？") == "質問 Q1: 納期短縮(可能) = ?"

    def test_genzai_is_not_subject(self):
        assert "主体=現在" not in jir("現在は出荷している。")

    def test_compound_noun_ending_in_adverbial_suffix_is_an_argument(self):
        # 「委託先」の 先 は単独では副詞可能だが、複合名詞句の末尾なので項である。
        assert (
            jir("委託先は仕様書を受領しなかった。")
            == "事実 F1: 受領する(主体=委託先, 対象=仕様書) = 偽"
        )

    def test_ordinary_noun_topic_still_becomes_subject(self):
        assert jir("試合は中止か？") == "質問 Q1: 中止(主体=試合) = ?"


class TestTeIruIsAspectNotPredicate:
    """「〜ている」の 居る は相の標識であって述語ではない。

    否定形「確認していない」は文末演算子として剥がれるため従来も正しかった。
    肯定形だけが 居る(主体=花子, 対象=報告書) に潰れていた。
    """

    def test_declarative_teiru(self):
        assert (
            jir("花子は報告書を確認している。")
            == "事実 F1: 確認する(主体=花子, 対象=報告書) = 真"
        )

    def test_passive_teiru(self):
        assert jir("資料は提出されている。") == "事実 F1: 提出する(対象=資料) = 真"

    def test_negative_teiru_unchanged(self):
        assert (
            jir("花子は報告書を確認していない。")
            == "事実 F1: 確認する(主体=花子, 対象=報告書) = 偽"
        )

    def test_condition_clause_teiru(self):
        assert (
            jir("免許を保有していれば運転できる。")
            == "規則 R1: もし 免許保有() = 真 ならば 運転(可能) = 真"
        )

    def test_iru_as_main_verb_survives(self):
        # 「て」が前になければ 居る は本動詞である。
        assert jir("太郎は席にいる。") == "事実 F1: 居る(主体=太郎, 相手=席) = 真"


class TestAspectualCompletionFolds:
    """完了動詞は行為の終了を述べるだけで、命題は行為そのものである。"""

    def test_oeru_folds_into_action(self):
        assert (
            jir("原田は品質記録の確認を終えた。")
            == "事実 F1: 確認する(主体=原田, 対象=品質記録) = 真"
        )

    def test_kanryou_folds_into_action(self):
        assert (
            jir("杉本は稟議書の作成を完了した。")
            == "事実 F1: 作成する(主体=杉本, 対象=稟議書) = 真"
        )

    def test_sumaseru_folds_into_action(self):
        assert (
            jir("山田は報告書の提出を済ませた。")
            == "事実 F1: 提出する(主体=山田, 対象=報告書) = 真"
        )

    def test_agent_marked_by_niyoru_becomes_subject(self):
        assert (
            jir("杉本による品質記録の確認が完了した。")
            == "事実 F1: 確認する(主体=杉本, 対象=品質記録) = 真"
        )

    def test_bare_action_without_modifier(self):
        assert jir("田中は検査を終えた。") == "事実 F1: 検査する(主体=田中) = 真"

    def test_unmodified_subject_is_not_folded(self):
        # 「作業が完了した」の 作業 は連体修飾を持たない。畳み込まない。
        assert jir("作業が完了した。") == "事実 F1: 完了する(主体=作業) = 真"

    def test_negation_survives_folding(self):
        assert jir("工事は完了していない。") == "事実 F1: 完了する(主体=工事) = 偽"
