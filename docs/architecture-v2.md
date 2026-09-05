# KOTOWAKE v2 Architecture

> **Status (2026-09-05): v2 comparison baseline.** This document remains the
> contract for existing v2 behavior. New V3 mathematical-core work is governed
> by [v3/README.md](v3/README.md) and must not silently alter this baseline.

この文書は、新構想における KOTOWAKE の主要アーキテクチャを定義する。
AGENTS.md と CLAUDE.md の v2 方針は本書を参照する。

## 1. 目的

KOTOWAKE v2 は、自然言語 QA を直接学習するチャットモデルではない。
目的は、自然日本語と論理表現の間に学習可能な入出力層を置き、
非学習の論理層で推論し、その論理トレースに忠実な日本語回答を返すことである。

```text
日本語入力
  ↓
入力NN層 / 規則NLP
  ↓
JIR / AST 候補 + 不確実性 + 穴
  ↓
正規化 / validator
  ↓
非学習の論理層
  ↓
結論 / 矛盾 / 不足前提 / 論理トレース
  ↓
出力層（制約レンダラ または Trace-grounded NN）
  ↓
日本語回答
```

直接経路は禁止する。

```text
日本語入力 → NN → 日本語回答
```

この経路は KOTOWAKE ではない。回答は必ず JIR / AST / 論理トレースのいずれかを
通過し、論理層の結果に接地していなければならない。

## 2. 三つの中間表現

v2 では次の三つを一級の成果物として扱う。

### JIR

人間可読な日本語論理 IR。外部境界、デバッグ、データセット、レビューに使う。

```text
事実 F1: 渡す(主体=太郎, 対象=本, 相手=花子) = 真
質問 Q1: 渡す(主体=太郎, 対象=本, 相手=花子) = ?
```

### AST

機械処理用の正準構造。JIR テキストの表記ゆれ、引数順、ID、空白、表層差を取り除く。
学習評価では、文字列完全一致より AST/スロット一致を優先する。

AST が保持すべき最小情報:

```text
kind: fact | rule | exception | query | quantified_query | focus | closed_world | priority
predicate
roles
modality
truth_value
conditions
conclusion
source_span
confidence
holes
```

### Trace

論理エンジンが返す証明列。最終回答は Trace に忠実でなければならない。

Trace が保持すべき最小情報:

```text
入力事実
発火した規則
失敗した条件
衝突
優先度による解決
最終結論
不足前提
```

## 3. 役割分担

### 入力層

入力層は日本語を JIR/AST 候補へ変換する。NN と規則ベース処理を併用してよい。

入力層の責務:

```text
述語抽出
役割抽出
助詞と語順の解釈
文末表現から真理値・様相を抽出
条件・例外・優先関係の検出
省略された項の候補生成
誤字脱字・表記ゆれ・同義表現の正規化
不確実な箇所を穴として出す
```

入力層がしてはいけないこと:

```text
論理推論を代行する
不足前提を推測で埋めて確定扱いする
validator を通らない JIR を確定出力にする
```

### 論理層

論理層は学習しない。決定的で、同じ入力に同じ出力を返す。

論理層の責務:

```text
JIR/AST の検証
知識ベースへの追加
前向き/後ろ向き推論
例外・優先度処理
有限ドメイン上の存在/全称質問
排他的限定の展開
明示スコープでの negation-as-failure / 閉世界推論
真理値計算
矛盾検出
不足前提発見
Trace 生成
```

### 出力層

出力層は Trace を日本語回答へ変換する。初期実装は決定的レンダラを優先する。
Trace-grounded NN を使う場合も、自由回答ではなく Trace verbalizer として扱う。

出力層の責務:

```text
結論を日本語で返す
根拠を Trace に沿って説明する
矛盾は矛盾として返す
不明は不明として返す
不足前提を質問に変える
```

出力層がしてはいけないこと:

```text
Trace にない理由を追加する
論理結果を流暢さのために変える
不明や矛盾を断定回答へ潰す
```

## 4. 学習目標

旧 M5 の `自然文 → JIR文字列` の次トークン予測は、v2 では主目標ではない。
補助タスクまたは baseline としてのみ扱う。

v2 の主な教師信号は次である。

```text
ASTスロット一致:
  kind / predicate / roles / truth_value / modality / conditions / conclusion

構造同値:
  語順違い・言い換えが同じ AST へ落ちるか

論理実行結果一致:
  生成 AST を logic engine に通した結果が期待結論と一致するか

Trace忠実性:
  回答文が Trace に含まれる結論・根拠・不足前提だけを述べているか

修復能力:
  validator エラーや型エラーを、正しい JIR/AST 候補へ修復できるか
```

旧目的関数:

```text
L = - Σ log P(JIR_token_t | JIR_token_<t, Japanese_input)
```

v2 で重視する目的関数:

```text
L = L_ast_slots
  + L_structure_equivalence
  + L_logic_result
  + L_trace_faithfulness
  + L_repair
```

実装初期は微分可能でない logic_result / trace_faithfulness を直接 loss に入れなくてよい。
ただし評価指標として必ず測り、データフィルタと再学習ループに使う。

## 5. データ形式

v2 の学習データは Q-A ペアだけでは不十分である。
最低限、次の情報を持つ。

```json
{
  "input": "仕様変更がなければ納期短縮は可能。ただし部品納入が遅れた場合は不可能。",
  "target_jir": "...",
  "target_ast": {},
  "logic_result": {},
  "trace": [],
  "answer": "今回は部品納入が遅れているため、納期短縮は不可能です。"
}
```

LLM でデータを作ってよい。ただし LLM は教師そのものではなく、候補生成器である。
採用条件は次の通り。

```text
parser が通る
validator が通る
logic engine の結果が期待結論と一致する
Trace と answer が矛盾しない
同義パラフレーズが同じ AST に落ちる
```

## 6. 評価指標

v2 では token loss だけで進捗判断しない。

必須指標:

```text
parse_ok
valid_ok
ast_slot_f1
predicate_accuracy
role_accuracy
truth_value_accuracy
logic_result_accuracy
trace_faithfulness
missing_premise_accuracy
contradiction_accuracy
answer_groundedness
```

`content_match` が 0% のまま loss が下がる状態は、学習成功ではなく失敗である。

## 7. 旧M5の扱い

旧 M5 の自由生成 seq2seq は、次の理由で主線から外す。

```text
JIR構文は学べても論理スロットが一致しない
teacher forcing の token loss が意味一致を保証しない
入力を使わず target prefix だけで loss が下がる可能性がある
```

今後は `models/` に残す場合も experimental baseline として扱う。
新規開発は `JIR/AST/Trace` を通るパイプラインを主線にする。

## 8. 開発順序

```text
1. v2 文書化とGit分岐
2. AST正準化 API の固定
3. JIR <-> AST の往復テスト
4. Trace のデータ構造と永続化形式
5. v2 dataset schema
6. 入力層: 規則NLP + NN候補生成
7. AST候補 ranking / repair
8. logic engine 実行評価
9. Trace-grounded renderer
10. Trace-grounded NN verbalizer
```
