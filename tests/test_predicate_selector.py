"""述語選択器の形と、学習スクリプトのデータ整形を固定する。

モデルの精度はテストしない（学習結果はデータに依存する）。
テストするのは、**基準線を書かずに数字を出せない**という設計と、
入出力の形が壊れていないことである。
"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from kotowake.models.predicate_selector import (  # noqa: E402
    PredicateSelector,
    SelectorConfig,
)


class TestModelShape:
    def test_forward_returns_one_logit_per_label(self):
        config = SelectorConfig(vocab_size=50, num_labels=7, embed_dim=16, hidden_dim=24)
        model = PredicateSelector(config)
        sentence = torch.randint(1, 50, (4, 20))
        rule = torch.randint(1, 50, (4, 6))
        out = model(sentence, sentence != 0, rule, rule != 0)
        assert out.shape == (4, 7)

    def test_padding_does_not_change_the_answer(self):
        # padding を平均に混ぜていたら、長さを変えると答えが動いてしまう。
        torch.manual_seed(0)
        config = SelectorConfig(vocab_size=50, num_labels=5, embed_dim=16, hidden_dim=24)
        model = PredicateSelector(config).eval()
        sentence = torch.randint(1, 50, (1, 10))
        rule = torch.randint(1, 50, (1, 4))
        padded_sentence = torch.cat([sentence, torch.zeros(1, 12, dtype=torch.long)], 1)
        with torch.no_grad():
            a = model(sentence, sentence != 0, rule, rule != 0)
            b = model(padded_sentence, padded_sentence != 0, rule, rule != 0)
        assert torch.allclose(a, b, atol=1e-4)

    def test_rule_predicate_changes_the_answer(self):
        # 規則層の述語を無視するモデルになっていないこと。
        torch.manual_seed(0)
        config = SelectorConfig(vocab_size=50, num_labels=5, embed_dim=16, hidden_dim=24)
        model = PredicateSelector(config).eval()
        sentence = torch.randint(1, 50, (1, 12))
        with torch.no_grad():
            a = model(sentence, sentence != 0, torch.tensor([[2, 3, 4, 0]]), torch.tensor([[1, 1, 1, 0]]).bool())
            b = model(sentence, sentence != 0, torch.tensor([[9, 8, 7, 0]]), torch.tensor([[1, 1, 1, 0]]).bool())
        assert not torch.allclose(a, b)


class TestTrainingDataExtraction:
    def test_only_mismatched_predicates_become_examples(self):
        from train_predicate_selector import predicates

        gold = "事実 F1: 確認する(主体=原田, 対象=稟議書) = 真"
        assert predicates(gold) == ["確認する"]

    def test_variables_are_not_predicates(self):
        from train_predicate_selector import predicates

        rule = "規則 R1: もし 会員(主体=?X) = 真 ならば 割引(主体=?X) = 真"
        assert predicates(rule) == ["会員", "割引"]

    def test_warning_lines_are_ignored(self):
        from train_predicate_selector import predicates

        text = "# 警告: 例外の結論を継承できない: 'x'\n事実 F1: 提出する(主体=大田) = 真"
        assert predicates(text) == ["提出する"]
