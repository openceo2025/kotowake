# Git Workflow

KOTOWAKE v2 では、旧M5の実験と新構想の設計変更を混ぜない。

## ブランチ

```text
main
  安定した論理コアと合意済みドキュメントを置く。

v2-logic-trace-architecture
  新構想の設計文書、AST/Trace中心の実装、評価器を進める作業ブランチ。
```

## コミット粒度

推奨する粒度:

```text
docs: v2 architecture direction
schema: add canonical AST model
trace: persist proof trace records
eval: add AST/logic-result metrics
models: mark seq2seq M5 as experimental
```

データ生成物、checkpoint、実験ログは原則コミットしない。
再現に必要なものはスクリプト、seed、設定ファイルとして保存する。

## 現在の移行方針

既存の `jir/logic/dialogue` は継続利用する。
旧 `models/` の自然文→JIR seq2seq は削除せず、baseline / experimental として扱う。

新規実装では、最終回答が次の経路を迂回しないことをレビュー条件にする。

```text
Japanese input -> JIR/AST -> logic engine -> Trace -> Japanese answer
```

