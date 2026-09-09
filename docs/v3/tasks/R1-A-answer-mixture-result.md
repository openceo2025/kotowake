# R1-A 実装結果

状態: **R1-A完了（独立読解レビュー通過）。R1全体は未完了。**

日付: 2026-09-09 / 起点: `010cda1` / 契約: [r1-answer-mixture.1](R1-A-answer-mixture.md)

## 実装

`Interpretation`、`AnswerBatch`、`evaluate_batch`を新しい`connection`名前空間に追加した。入力は既存M1のFactorGraph/Queryと、注入したFraction重みである。

- 各候補をM1で個別に正規化し、共通の型付き回答空間へ統合する。
- 同じ答えになる曖昧さでは回答する。答えが分かれる場合はCLARIFY。
- 失敗候補・省略候補の重みをFractionのまま未解決として残し、成功分を再正規化しない。
- N、B、全候補不整合、探索/計算未完了を区別する。
- 全体予算超過はソルバー実行前に判定する。候補順によって実行対象を選ばない。
- 数値underflowで正のsupportが消える場合、その候補をNUMERICAL_FAILUREにする。
- 成功候補はM1のTrace全体を保持する。失敗候補のfactor_usesは入力された因子の台帳であり、実行成功の証明ではない。

## 実測

| 注入した固定ケース | 経路 | 回答/未解決 |
|---|---|---|
| 名前の指定と同名制約 | ANSWER | ハル |
| 二つの指示対象が共にハル | ANSWER | ハル |
| ハル/アキに分かれる二解釈 | CLARIFY | 各1/2 |
| アキの候補を明示選択して再入力 | ANSWER | アキ |
| 重み1/2の候補しか探索できていない | INCOMPLETE | ハルの既知mass1/2、未解決1/2 |
| 一方の候補だけ不整合 | INCOMPLETE | ハルの既知mass1/2、未解決1/2 |
| Nを明示した四値因子 | UNKNOWN | Nに1 |
| Bを明示した四値因子 | CONTRADICTION | Bに1 |

CLIもWSL2から実行し、stdoutのJSONを再解析して上記8件を確認した。

```powershell
wsl.exe -d Ubuntu-22.04 --cd /mnt/c/dev/kotowake -- .venv/bin/python -m kotowake.v3.connection.demo
```

## 検証

```text
実装前対象テスト: ModuleNotFoundErrorで失敗（新モジュール未実装）
対象テスト:       52 passed
公式WSL2全体:    2070 passed, 2 warnings in 188.75s / exit 0
独立契約レビュー: 重大不整合なし、実装開始可
独立コードレビュー: 重大問題なし、契約との照合通過
git diff --check: 合格
```

テストのparametrizeにiteratorを渡した非推奨警告をtuple化で解消した。期待値/指標は変更していない。最終全体実行に残った2警告は既存SWIG由来。

独立レビュー担当は`plan_fast_path_audit`。契約と実装を別段階で読み取り照合した。担当はソース/期待値を作成せず、テスト実行は主担当が行った。直接参照式による9組の小table比較、domain対応、ID改名、因子順、無関係変数、定数倍率、失敗経路をテストで確認した。これは別モデルでの性能比較や日本語意味のレビューではない。

## 変更境界と限界

- 既存M0/M1、v2、既存テスト、依存宣言は変更なし。
- 新規コードは`src/kotowake/v3/connection/`だけ、新規テストは`tests/v3/test_r1_answer_mixture.py`だけ。
- 入口文書の担当を、所有者の最新指示に合わせOpus固定からAstra・mediumへ同期した。
- 封印データの直接開封・失敗例分析、課金API、モデル学習、UI変更はなし。既存の正式全体テストは実行した。
- ユーザーの未追跡`.claude/`は変更・stageしない。

**未実装:** 意味プログラム→因子コンパイラ、同一出典の融合/訂正、日本語の解析/学習、確認質問の自然文生成、実際の会話履歴更新。question_idは呼出し側の対応宣言であり、異なる候補が本当に同じ質問の解釈かはまだ検証しない。

今回の成果は「事前に作った候補の答えを、欠落を隠さず統合する」部分。次はR1の意味コンパイラを固定契約へ落とす。これを日本語理解やR1全体の完了として扱わない。
