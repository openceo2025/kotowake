"""れる/られる の受身・可能の読み分けを回帰テストとして固定する。

直接受身は目的語を主語へ繰り上げるので、「を」で標示された目的語が
文中に残っていれば受身ではない。「割引を受けられる」は可能である。
統語だけで決まるので語彙辞書は要らない。
"""

from kotowake.nlp.converter import natural_to_jir


def jir(text: str) -> str:
    return natural_to_jir(text)


class TestPotentialReading:
    """「を」格が残っているなら可能。"""

    def test_wo_object_makes_it_potential(self):
        assert jir("会員は割引を受けられる。") == (
            "事実 F1: 受ける(主体=会員, 対象=割引, 可能) = 真"
        )

    def test_ichidan_potential(self):
        assert jir("太郎は刺身を食べられる。") == (
            "事実 F1: 食べる(主体=太郎, 対象=刺身, 可能) = 真"
        )


class TestPassiveReadingPreserved:
    """「を」格が無いなら受身。役割の読み替えも従来通り。"""

    def test_simple_passive(self):
        assert jir("資料は提出されている。") == "事実 F1: 提出する(対象=資料) = 真"

    def test_niyori_agent(self):
        assert jir("原田により品質記録が作成された。") == (
            "事実 F1: 作成する(主体=原田, 対象=品質記録) = 真"
        )

    def test_passive_question_topic_is_patient(self):
        assert jir("調査は開始されるか？") == "質問 Q1: 開始する(対象=調査) = ?"
