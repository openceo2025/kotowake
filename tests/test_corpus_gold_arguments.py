"""gold の役割値が本文から辿れるかの検査を固定する。

gold が 対象=稟議書 と言うのに本文のどこにも稟議書が無ければ、
その gold はその文の gold ではない。パラフレーズが引数ごと落としたのに
元の gold を引き継いだデータを、審査に回す前に落とす。

判断ではなくコード。根拠は gold JIR そのものにある。
"""

from kotowake.v2.corpus.gates import run_mechanical_checks

GOLD = "事実 F1: 確認する(主体=原田, 対象=稟議書) = 真"


class TestGoldArgumentsTraceable:
    def test_all_present(self):
        checks = run_mechanical_checks(
            "原田は稟議書を確認した。", "原田さんが稟議書をチェックしました。", GOLD
        )
        assert checks.gold_arguments_traceable
        assert checks.ok

    def test_missing_argument_is_rejected(self):
        # 稟議書 が本文のどこにも無い。この gold は復元できない。
        checks = run_mechanical_checks(
            "原田は稟議書を確認した。", "原田さんの確認、取れたよ。", GOLD
        )
        assert not checks.gold_arguments_traceable
        assert not checks.ok
        assert any(f.startswith("gold_arguments_lost") for f in checks.failures)
        assert "稟議書" in "".join(checks.failures)

    def test_abbreviation_counts_as_traceable(self):
        # VPNサービス -> VPN、品質記録 -> 記録 は正当な短縮。
        gold = "事実 F1: 契約する(対象=VPNサービス) = 真"
        checks = run_mechanical_checks(
            "VPNサービスを契約する。", "VPN契約します。", gold
        )
        assert checks.gold_arguments_traceable

    def test_variables_and_numbers_are_not_required(self):
        gold = (
            "規則 R1: もし 会員(主体=?X) = 真 ならば 割引(主体=?X) = 真\n"
            "事実 F2: 上限(値=50) = 真"
        )
        checks = run_mechanical_checks("会員は割引。", "会員なら割引だ。", gold)
        assert checks.gold_arguments_traceable

    def test_check_is_skipped_without_gold(self):
        # gold を渡さなければ判定しない。既存の呼び出しを壊さない。
        checks = run_mechanical_checks("原田は稟議書を確認した。", "確認できたよ。")
        assert checks.gold_arguments_traceable
        assert checks.ok

    def test_single_character_values_are_ignored_by_traceability(self):
        # 1 文字の値は偶然の一致が多すぎるので見ない。
        gold = "事実 F1: 出席する(主体=甲) = 真"
        checks = run_mechanical_checks("甲が出席した。", "出席がありました。", gold)
        assert checks.gold_arguments_traceable
