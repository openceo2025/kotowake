"""JIR 注釈契約 v1 の lint と正規化（G3a）。

正は [docs/jir-annotation-contract.md](../docs/jir-annotation-contract.md)。

## この lint が要る理由

同じ意味を二通りに書ける状態では、正しい出力が評価集合によって
正解にも不正解にもなる。85% というゲートは、その前に契約が要る。

実測（`scripts/annotation_split_audit.py`、19047 件）:

```text
同じ入力に別の gold          173 件 → 意味キーで衝突するもの 0（並び順の違い）
同じ値に別の役割名             16 組 → ほぼ二項関係の向き違い（別の文）
同じ概念に別の述語表記         18 語幹 → **これが本体**
```

## 契約が規則層に有利ではないこと

R1 と R2 は規則層の当時の出力に**反する**方向へ決めた。
`提出する(…)` を出していたし、「出荷は可能か」を `可能(主体=出荷)` と読んでいた。
全部が有利な契約が出てきたら、それは意味ではなく点数から書いたことを疑う。
"""

import json
from pathlib import Path

import pytest

from kotowake.jir.annotation_contract import (
    CONTRACT_VERSION,
    canonical_atom,
    canonical_predicate,
    conforms,
    normalize_jir,
    normalize_record,
    split_modal,
    violations,
)
from kotowake.jir.ast import AstDocument
from kotowake.nlp.converter import natural_to_jir

ROOT = Path(__file__).resolve().parents[1]


class TestR1PredicativeElementsAreNotPartOfTheName:
    @pytest.mark.parametrize(
        "name,expected",
        [
            ("提出する", "提出"),
            ("施錠保管する", "施錠保管"),
            ("有効である", "有効"),
            ("確認した", "確認"),
            ("記録します", "記録"),
        ],
    )
    def test_it_strips_them(self, name, expected):
        assert canonical_predicate(name) == expected

    @pytest.mark.parametrize("name", ["渡す", "濡れる", "触れる", "降る", "高い"])
    def test_a_verb_is_not_a_sahen_noun_plus_suru(self, name):
        # 語彙項目が動詞そのものなら終止形が正準形。剥がす対象ではない。
        assert canonical_predicate(name) == name

    def test_a_one_character_stem_is_left_alone(self):
        # 剥がした残りが語彙項目として立たないものは剥がさない。
        # 誤って剥がせば、別の述語と衝突した名前が黙って作られる。
        assert canonical_predicate("面する") == "面する"

    def test_it_is_idempotent(self):
        once = normalize_jir("事実 F1: 提出する(主体=佐藤) = 真")
        assert normalize_jir(once) == once


class TestR2ModalsAreBareTokens:
    def test_a_buried_modal_moves_into_the_arguments(self):
        assert canonical_atom("利用可能(対象=資料)") == "利用(対象=資料, 可能)"

    def test_it_does_not_duplicate_an_existing_token(self):
        assert canonical_atom("利用可能(対象=資料, 可能)") == "利用(対象=資料, 可能)"

    def test_negated_possibility_is_not_rewritten(self):
        # 「不可能」は真理値の反転を伴う。機械的に書き換えられないので触らない。
        assert split_modal("購入不可能") == ("購入不可能", None)
        assert violations("事実 F1: 購入不可能(対象=品) = 真")

    def test_a_modal_as_the_predicate_is_a_violation(self):
        # 様相が述語になると基底命題が消える。
        found = violations("質問 Q1: 可能(主体=出荷) = ?")
        assert any(v.rule == "R2" for v in found)

    def test_a_correct_modal_atom_passes(self):
        assert conforms("質問 Q1: 出荷(対象=品, 可能) = ?")


class TestR3RoleNamesAreClosed:
    def test_a_known_role_passes(self):
        assert conforms("事実 F1: 渡す(主体=太郎, 相手=花子, 対象=本) = 真")

    def test_an_unknown_role_is_refused(self):
        found = violations("事実 F1: 渡す(受取人=花子) = 真")
        assert any(v.rule == "R3" for v in found)

    def test_a_bare_token_that_is_not_a_modal_is_refused(self):
        found = violations("事実 F1: 出荷(対象=品, たぶん) = 真")
        assert any(v.rule == "R2" for v in found)

    def test_variables_are_not_treated_as_predicates(self):
        assert conforms("規則 R1: もし 会員(主体=?X) = 真 ならば 割引(主体=?X) = 真")


class TestR5OrderIsNotNormalized:
    def test_statement_order_is_left_alone(self):
        # 並び順は意味を持たない。比較は意味キーが行う。
        # ここで並べ替えれば、意味を変えない差分が全件に出て本当の差分が埋もれる。
        text = "質問 Q1: 出荷(対象=品) = ?\n事実 F1: 出荷(対象=品) = 真"
        assert normalize_jir(text) == text

    def test_role_order_is_left_alone(self):
        assert canonical_atom("以下(右=90, 左=35)") == "以下(右=90, 左=35)"


class TestARecordStaysConsistent:
    """行の中で版が食い違わないこと。"""

    RECORD = {
        "id": "x",
        "input": "佐藤が報告書を提出した。",
        "target_jir": "事実 F1: 提出する(主体=佐藤, 対象=報告書) = 真",
        "target_ast": {
            "facts": [
                {
                    "stmt_id": "F1",
                    "literal": {
                        "atom": {
                            "predicate": "提出する",
                            "roles": {"主体": "佐藤", "対象": "報告書"},
                            "modality": None,
                        },
                        "value": "真",
                        "mode": "asserted",
                    },
                }
            ],
            "holes": [{"role": "相手"}],
        },
        "logic_result": {
            "queries": [{"atom": "提出する(主体=佐藤, 対象=報告書)", "value": "真"}]
        },
        "answer": "佐藤が報告書を提出しました。",
    }

    def test_jir_ast_and_logic_result_all_move(self):
        record = json.loads(json.dumps(self.RECORD))
        assert normalize_record(record)
        assert record["target_jir"] == "事実 F1: 提出(主体=佐藤, 対象=報告書) = 真"
        atom = record["target_ast"]["facts"][0]["literal"]["atom"]
        assert atom["predicate"] == "提出"
        assert record["logic_result"]["queries"][0]["atom"].startswith("提出(")

    def test_information_only_in_the_ast_survives(self):
        # AST を JIR から作り直すと、JIR に無い情報が黙って消える。
        record = json.loads(json.dumps(self.RECORD))
        normalize_record(record)
        assert record["target_ast"]["holes"] == [{"role": "相手"}]

    def test_natural_language_fields_are_untouched(self):
        record = json.loads(json.dumps(self.RECORD))
        normalize_record(record)
        assert record["input"] == self.RECORD["input"]
        assert record["answer"] == self.RECORD["answer"]

    def test_it_is_idempotent(self):
        record = json.loads(json.dumps(self.RECORD))
        normalize_record(record)
        assert not normalize_record(record)


class TestTheRuleLayerEmitsTheContractForm:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("監視員が報告書を提出した。", "提出(主体=監視員, 対象=報告書)"),
            ("入構証は有効である。", "有効(主体=入構証)"),
            ("監視ツールを利用可能。", "利用(対象=監視ツール, 可能)"),
        ],
    )
    def test_it_does(self, text, expected):
        assert expected in natural_to_jir(text)

    def test_its_output_conforms(self):
        for text in (
            "佐藤が報告書を提出した。",
            "承認済の場合はクラウドストレージを利用可能。",
            "仕様変更がなければ納期短縮は可能。",
        ):
            out = natural_to_jir(text)
            assert conforms(out), (text, [str(v) for v in violations(out)])


class TestTheMigratedCorporaConform:
    """移行の結果を固定する。ここが落ちたら、契約に反する gold が入っている。"""

    MIGRATED = (
        "examples/v2_corpus_train_v4.jsonl",
        "examples/evaluation_v2/20260805-v3/calibration.v2.jsonl",
        "examples/v2_dev_v3.jsonl",
    )

    @pytest.mark.parametrize("name", MIGRATED)
    def test_no_record_violates_the_contract(self, name):
        path = ROOT / name
        if not path.is_file():
            pytest.skip(f"{name} が無い")
        bad = []
        for index, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            gold = str(json.loads(line).get("target_jir") or "")
            if gold and violations(gold):
                bad.append(index)
        assert not bad, f"{name}: {len(bad)} 行が契約違反（最初は {bad[0]} 行目）"

    @pytest.mark.parametrize("name", MIGRATED)
    def test_every_row_declares_the_contract_version(self, name):
        path = ROOT / name
        if not path.is_file():
            pytest.skip(f"{name} が無い")
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            declared = (record.get("metadata") or {}).get(
                "annotation_contract"
            ) or record.get("annotation_contract")
            assert declared == CONTRACT_VERSION

    @pytest.mark.parametrize("name", MIGRATED)
    def test_every_gold_still_parses(self, name):
        path = ROOT / name
        if not path.is_file():
            pytest.skip(f"{name} が無い")
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            gold = str(json.loads(line).get("target_jir") or "")
            if gold:
                AstDocument.from_jir_text(gold)


class TestTheQuarantineIsRecorded:
    """R4 未適合は自動移行せず隔離する。"""

    PATH = ROOT / "docs/contract/contract-v1-quarantine.json"

    def test_the_list_exists_and_is_excluded_from_scoring(self):
        if not self.PATH.is_file():
            pytest.skip("隔離リストが無い")
        held = json.loads(self.PATH.read_text(encoding="utf-8"))
        assert held["annotation_contract"] == CONTRACT_VERSION
        assert held["excluded_from_scoring"] is True
        assert sum(held["counts"].values()) > 0
