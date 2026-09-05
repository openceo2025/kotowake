# KOTOWAKE 今後の開発方針と実行タスク v3

> **Status (2026-09-05): historical v2-improvement task board.** The `v3` in
> this filename predates the new mathematical-core architecture. Do not resume
> these P4 tasks as current V3 work. Start at [v3/README.md](v3/README.md) and
> use [v3/tasks.md](v3/tasks.md).

作成日: 2026-08-11

基準コミット: `f350e4c`（M1完了時点）

対象ブランチ: `v2-logic-trace-architecture`

この文書は、`docs/roadmap-v3.md` §8 のゲートを、現在のリポジトリから
実行できる大きさのタスクへ展開したものである。`docs/tasks-v2.md` は完了済みの
履歴として変更しない。安全契約が競合する場合は `AGENTS.md`、注釈の意味が
競合する場合は `docs/jir-annotation-contract.md` を優先する。

---

## 1. 結論

当面の主目標は、**自然日本語から正しい JIR / AST 候補を作り、安全に一つを
選ぶ入力境界を育てること**である。論理コアを作り直したり、先にモデルを
大型化したりはしない。

開発順は次で固定する。

```text
学習成果物と候補生成の契約を整える
→ 候補が正解へ届くことを oracle で確認する
→ 意味族を分離した役割データを作る
→ 小型選択器を 3 seed で測る
→ 新しい internal を一度だけ測る
→ 構造候補を増やす
→ 契約整合した blind-v4 を一度だけ測る
```

出荷構成は、すべてのゲートを通るまで `rule_only` のままにする。

---

## 2. 現在地

### 2.1 完成している部分

- JIR parser / validator、canonical AST
- 事実、規則、例外、優先、量化、閉世界、制約、矛盾、不足前提
- Logic Engine、Trace、Trace-grounded renderer、対話経路
- データ provenance、hash boundary、評価集合の隔離、one-shot receipt
- 注釈契約 `jir-annotation-contract.v1+R6`
- balanced development set `dev_v4`
- 入力由来の型付き候補と oracle 測定基盤

したがって、現在の主なボトルネックは論理エンジンではなく、
**日本語から述語・項・役割・命題構造を復元する入口**である。

### 2.2 基準値

| 対象 | 現在値 | 読み方 |
|---|---:|---|
| テスト | 1515 passed, 2 warnings | M2実装後のWSL2実測 |
| train v7 rolecov | 2374 行 | train v5 2370 + 是正済み人手確認4 |
| calibration v4 content | 1033/1187 = 87.0% | 1000 行が易しい L0。製品精度ではない |
| calibration v4 logic | 667/787 = 84.8% | applicable 787 |
| dev_v4 content | 109/409 = 26.7% | 多様な文型に対する現在の厳しい基準 |
| dev_v4 logic | 86/236 = 36.4% | applicable 236 |
| dev_v4 typed oracle | 119/409 = 29.1% | `NiSelectionGate` 比較経路。従来118以上 |
| 消費済み PhaseA | 99/369 = 26.8% | 再測定・失敗例の採掘をしない |
| 出荷 | `rule_only` | NN は未採用 |

### 2.3 直近の4文が意味すること

日本語話者による確認で、次の4役割は確定した。

```text
適合  規格Z       対象
封印  監査員      主体
寄託  資料庫      相手
移行  新環境Z     方向
```

これは重要な seed だが、各役割1文だけなので、汎化能力や安全性を測る量ではない。
P4-105B/C後の入力由来候補を読み取り測定すると、この4文は次の状態になった。

```text
rule-only  0/4
typed oracle  4/4
候補数 平均 23.25 / 最大 51（NiSelectionGate後）
```

これは、学習前に「入力根拠付き候補が正解へ届く」ことを4役割seedで確認した状態である。
ただし4文は汎化評価ではなく、次のrole-heldoutを作るための契約seedにすぎない。
是正前のtrain v6にあった不整合は、v7へ持ち越していない。

- v7では `answer`、AST、logic_result、Traceをtarget JIRから再生成した
- v7のhuman review metadataはpendingを持たず、昇格元quarantineは履歴として保持する
- `train-active-v7-rolecov`を固定commitment付きpolicyへ登録した
- A/B比較経路をtyped candidates、`NiSelectionGate`、v7 policyへ配線した
- 「に」の候補inventoryを主体・対象を含む7役割へ統一した

よって、次に大きなデータ生成や NN 学習へ進んではならない。

### 2.4 評価資産の扱い

- 既存 internal 496 行は、版名が違っても実体 SHA が
  `sha256:238459c35caeeeb03f7a9b310212578f7ca3d713baaabd5b7951874234de75d4`
  で同一であり、その SHA の receipt は既に `claimed` である。**未消費として
  再利用しない。** 次回は新しい内容・新しい SHA の internal を作る。
- blind-v3 は形式上未消費だが、gold が契約 v0、capability 情報も無い。
  **開封せず、契約 v1+R6 の blind-v4 を作る。**
- `dev_v4` の個別誤答から規則、辞書、学習文を作らない。集計による回帰確認だけに使う。
- calibration は開発診断に使えるが、87.0% を製品精度として公表しない。

---

## 3. 譲らない開発方針

1. NN は候補の生成・順位づけを補助してよいが、真理値、否定、例外、優先、
   量化、証明を決める最終権限を持たない。
2. 正解が候補集合に無い状態でモデルを訓練しない。毎回 `oracle > rule-only` を先に測る。
3. 同じ意味族、述語族、表層変種を train と評価へ分けない。分割は起草前に固定する。
4. 起草者と同じ判断主体が同じセッションで train 昇格を承認しない。
5. 人間の確認が必要なのは曖昧・対立した項目だけでよい。別セッションのモデル、
   独立した機械検査も `review_method` を記録すれば使える。
6. historical corpus、消費済み評価、sealed gold を上書きしない。必ず新しい版を作る。
7. 集計値だけでなく、能力層、役割、文型、gate、fix、break、seed 分散を報告する。
8. 有料 API、大規模生成、internal/blind の実行は、明示されたゲート前に行わない。
9. 一つでも既知の安全例を壊したら、その構成は出荷しない。
10. 任意の日本語で exact JIR 85% を短期目標にしない。まず管理された業務文体で
    検証可能な純増を作る。

---

## 4. タスクボード

| ID | 状態 | タスク | 依存 |
|---|---|---|---|
| P4-105A | DONE | 4役割 seed の隔離、独立確認、train v6 materialize | — |
| P4-105B | DONE | train v6 の不整合を後継 v7 で解消し、policyへ固定 | P4-105A |
| P4-105C | DONE | 「に」の7役割 inventory と typed candidate 経路を統一 | P4-105B |
| P4-105D | DONE | 独立した role candidate-dev v1 を作成・レビュー | P4-105C |
| P4-105E | DONE | role candidate-dev 上で oracle gate を測定 | P4-105D |
| P4-106 | DONE | role corpus v2 を意味族分離して整備 | P4-105E |
| P4-107 | DONE (bounded safety) | morphology-first / Japanese subword の3-seed選択実験 | P4-106 |
| P4-108 | DONE (bounded) | 新しい internal を作成し、一度だけ測定 | P4-107 合格 |
| P4-109 | DONE (bounded) | 命題構造の型付き候補を段階追加 | P4-105E |
| P4-110 | DONE (measurement) | blind-v4 を独立作成し、固定構成を一度だけ測定 | P4-108 と P4-109 |
| P4-111 | NEXT / NOT APPROVED | 限定業務領域の pilot / release 判定 | P4-110 結果レビュー |

---

## 5. 実行タスク

### P4-105B — train v7 rolecov の真正性と六要素整合

目的: 人手確認済み4文を、履歴を壊さず本当に学習へ渡せる成果物にする。

実装:

- train v6 と既存4行を上書きしない
- 正しい `answer` を Trace から再生成する
- approved 行から `pending`、`未レビュー`、active schema としての quarantine 残留をなくす
- `promoted_from_tier=quarantine` などの昇格履歴は provenance として保持する
- 人が確認した範囲と機械検査した範囲を metadata で分ける
- 是正済み supplement v2 と `train_v7_rolecov` を新規 materialize する
- boundary manifest を作り、外部 policy と注釈契約表へ commitment を固定する
- 読込、語彙構築、CUDA 初期化より前に policy 違反を拒否する

完了条件:

- 4/4 で input / JIR / AST / logic_result / Trace / answer が整合する
- 4/4 で parse / validate / logic / Trace-grounding が通る
- approved 行の active tier/schema に `pending`、`未レビュー`、quarantine が残らない
- quarantine から昇格した履歴自体は失われない
- v5、v6、quarantine の内容と hash が不変
- 偽データと再署名 manifest の組が fail closed で拒否される
- 全テストと `git diff --check` が通る

停止条件:

- 4文の意味判断を変更する必要が生じた
- historical artifact の上書きが必要になった
- user-owned の mode-only 差分を巻き込む

### P4-105C — 「に」の役割 inventory と候補経路の統一

目的: 学習前に、正しい役割が候補集合へ必ず入る状態を作る。

正準 inventory の最低範囲:

```text
主体  対象  相手  場所  方向  時点  目的
```

単なる7択にはしない。受身、述語種別、複合助詞、入力中の格付き値など、
入力にある根拠で候補を限定する。定義は一か所に置き、候補生成、slot scorer、
監査、テストから共有する。

完了条件:

- 人手確認済み4文の gold が候補集合へ 4/4 入る
- 候補は入力中の該当値だけを変更する
- 同じ述語・値は文書全体で一貫して変更する
- 真理値、否定、様相、条件、例外、優先、命題数・種別を変えない
- 全候補が parse / validate を通り、生成順と ID が決定的である
- 候補数の上限64を維持し、最大・平均と打切り理由を報告する
- `dev_v4` の typed oracle 118/409 を下回らない
- `p4_100_compare` が typed candidates、`NiSelectionGate`、train v7 policy を
   実際の経路で共有する
- shipping は `rule_only` のまま

実測: 4役割seedのtyped oracleは4/4、NiSelectionGateを通るdev_v4は119/409
（従来118/409）。候補数は平均23.25、最大51。選択器の採用判定はまだ行わない。

停止条件:

- gold や評価IDを見て述語ごとの例外表を作る
- 入力に根拠のない役割を候補にする
- 候補爆発を隠して切り捨てる
- dev_v4 の既知保護例または既存単体テストを壊す

受入レポート: [v2-p4-105-m1.md](reports/v2-p4-105-m1.md)

### P4-105D — role candidate-dev v1

目的: 4文の暗記ではなく、未知述語でも候補が届くかを測る開発用集合を作る。

設計目標:

```text
7役割 × 5 predicate roots × 2表層形 = 70行
```

条件:

- predicate root と semantic root の割当を文の起草前に固定する
- train v7、dev_v4、calibration、internal、PhaseA、blind と
  normalized input / root / AST family / predicate lemma が重ならない
- 各役割で能動・受動・主題化など少なくとも2表層型を含む
- 単一テンプレートは10%以下、目標5%以下
- 「席にいる」「人に渡す」のような破壊防止 control を別枠で含める
- 最初は全行 quarantine。独立 review 後だけ candidate-dev へ昇格する
- reviewer 間の初回一致率を報告し、90%未満ならデータを増やさず契約を修正する
- 最終的な未解決 disagreement は0件にする

この review をユーザー本人が全件行う必要はない。別セッションのモデルと独立した
機械検査を通常経路とし、意味が割れた項目だけ日本語話者へ戻す。

### P4-105E — role oracle gate

目的: モデルではなく候補集合の表現力を測る。

完了条件:

- controlled role probe で gold 到達率100%
- rule-only より oracle が高い役割が4種類以上
- candidate-dev 全体で `oracle > rule-only`
- 到達しない行は、述語、役割、構造、parse、上限打切りへ排他分類する
- 既存 dev_v4 の oracle と安全回帰を併記する

未達なら P4-105C へ戻る。**P4-106 / P4-107 のデータ増量・学習は禁止する。**

### P4-105D/E 実施結果 — M2 役割候補成立

P4-105D は、起草前に固定した 7役割×5述語根×2表層形の70行と、
「席にいる」「人に渡す」の2 control 行を quarantine から作成した。
独立した機械レビュー（契約・役割根拠・入力変換到達性の別パス）で
72/72 の一致となり、`candidate_dev` probe へ昇格した。train へは昇格していない。

成果物:

```text
examples/quarantine/role_candidate_dev_v1.jsonl
examples/role_candidate_dev_v1.jsonl
docs/evaluation/v2-boundaries/role-candidate-dev-v1.boundary.json
docs/reports/v2-p4-105-m2-review.md
docs/reports/v2-p4-105-m2.md
```

P4-105E の実測は次のとおり。

```text
candidate-dev       rule 16/72 → oracle 72/72（+56）
役割行             oracle 70/70、control 2/2
oracle > rule       主体・対象・場所・方向・時点・目的の6役割
到達不能分類       0件
rule-first保持      72/72
既存 dev_v4        rule 109/409 → oracle 119/409（+10）
```

したがって M2 は合格とする。ただし候補の表現力が確認できただけで、
選択器の安全性や出荷精度を示すものではない。出荷構成は引き続き `rule_only`。
次は P4-106（意味族を分離した role corpus v2）であり、ここで学習や
fresh internal / blind の測定へ先回りしない。

### P4-106 — role corpus v2

Status: **DONE (2026-08-11)**.  See [v2-p4-106-role-corpus.md](reports/v2-p4-106-role-corpus.md).

目的: 述語暗記と表層暗記を分離して、役割選択を学べるデータを作る。

目標規模:

```text
7役割 × 35 predicate roots × 2表層形 = 490行

per role:
  train              20 roots
  candidate_dev       5 roots
  selector_tune       5 roots
  selector_holdout    5 roots
```

完了条件:

- split は起草前に固定し、同一 root の変種を分割しない
- split 間の normalized input / root / AST family / predicate lemma overlap が0
- 各役割、態、文体、単文・条件文を均衡させる
- 各 split で同一テンプレート5%以下
- candidate_dev だけを候補設計に使う
- selector_tune だけを閾値選択に使う
- selector_holdout は gold 封緘、固定実験一回、集計のみとする
- 全行を独立 review し、曖昧・不一致は quarantine のままにする
- 既存評価の失敗例・語彙・固有名を素材にしない

### P4-107 — 小型役割選択器の3-seed比較

Status: **DONE for bounded role safety (2026-08-11)**.  See [v2-p4-107-role-selector.md](reports/v2-p4-107-role-selector.md).  This is not a pretrained-BERT capability claim; production remains `rule_only`.

目的: 同じ候補集合から、安全に正解候補を選べるかを初めて測る。

比較:

```text
A 形態素優先の小型 encoder + typed candidate scorer
B 日本語 BERT encoder + 同じ typed candidate scorer
```

共通条件:

- train、候補、予算、seed 0/1/2、閾値手続き、上位層をそろえる
- 規則候補を必ず残し、棄権を許す
- 閾値は selector_tune だけで固定する
- selector_holdout の全 checkpoint 測定は一回の予定実験として同時に行う
- gated / ungated、gate open / close 理由、role macro-F1、content、logic、
  fix、break、seed 分散、oracle 回収率、VRAM を報告する

統合条件:

- 3 seed の各 seed で `break = 0` かつ `net gain > 0`
- 最悪 seed も合格する。平均だけで採用しない
- gate が実際に開く。全閉の結果を「同等」と呼ばない
- parse / validate / Trace-grounding の break が0
- 場所、相手、時点、目的、受身主体の保護例がすべて緑
- ensemble も同じ条件を満たす

一つでも失敗したら NN は出荷せず、`rule_only` を維持する。モデル大型化ではなく、
候補またはデータへ戻る。

### P4-108 — fresh internal one-shot

目的: 固定した候補・gate・selector が、未使用データでも規則正解を壊さないか確認する。

既存496行は再利用しない。契約 v1+R6 で、別の semantic roots と別の dataset SHA を持つ
新しい internal を独立作成する。

実行前条件:

- candidate generator、gate、3 checkpoint、ensemble、閾値、train hash、commitを固定
- train / internal の注釈契約が一致
- exact dataset SHA に receipt が存在しない
- receipt をデータ読込・推論より先に原子的に作る
- 例別出力を禁止し、集計だけを保存する

合格条件:

- observed `break = 0`
- `net gain > 0`
- rule-correct 例を299件以上含み、break 0時の片側95%上限を1%未満にする
- parse / validate / Trace-grounding の退行0
- content と logic の applicable_count、役割別指標を報告する

失敗、例外、中断でも receipt を消さず、再試行しない。不合格なら `rule_only` のまま。

### P4-109 — 命題構造候補

目的: 役割付け替えの外にある L2-L5 の大きな残差へ進む。

優先順:

1. 入力に明示標識がある EXCEPTION / PRIORITY
2. 全員・誰かなどの VARIABLE_RULE / FORALL
3. FOCUS
4. CLOSED_WORLD

各操作を別タスクにし、canonical AST の同時差分で対象を数える。単一 facet の件数だけで
優先しない。各操作は次の同じゲートを通す。

```text
独立 candidate-dev
→ 入力に根拠を持つ bounded candidate
→ 複数意味族で oracle > rule-only
→ 3 seed selector
→ 全seed break 0 かつ純増
```

真理値、否定、例外の有無を根拠なく反転する候補は禁止する。

### P4-110 — blind-v4

目的: 契約と分布が明示された、最終の一度だけの評価を作る。

作成条件:

- 契約 `jir-annotation-contract.v1+R6`
- 独立した author / reviewer
- train / dev / calibration / fresh internal と全隔離
- L0-L6 各50件以上、合計350件以上、L0 30%以下
- 同一テンプレート5%以下
- capability metadata は公開し、gold は封緘する
- public input hash、sealed gold hash、custody audit、one-shot receipt を用意する

blind-v3 は開封・再利用しない。blind-v4 の実行は、P4-108に合格し、かつ役割以外の
構造候補でも純増が確認された固定 release candidate に限る。失敗例を次の開発へ
還流しない。

### P4-111 — 限定業務 pilot

最初の適用先は、契約条件、設備手順、社内規則、判定基準など、語彙と文体を管理できる
領域から一つ選ぶ。一般チャットや任意日本語を対象にしない。

pilot の判定軸:

- exact JIR / logic_result
- 矛盾・不足前提の検出
- Trace と回答の忠実性
- 未知・棄権を正しく返す率
- 文型・述語を変えた held-out での安全性

#### P4-111A — benchmark infrastructure (DONE)

JFLDのmanifest固定、JIR/AST/Trace変換、semantic-family-held-out分割、共通scorerを
実装済み。これはpilotの評価配管完了を示すもので、JFLD公開testの学習・調整利用や
`rule_only`からの出荷構成変更を許可しない。

- manifest: `data/benchmarks/jfld/manifest.json`
- adapter: `src/kotowake/v2/fld/adapter.py`
- split: `src/kotowake/v2/fld/split.py`
- scorer: `src/kotowake/v2/fld/scorer.py`
- offline CLI: `scripts/jfld_manifest.py`, `scripts/adapt_jfld_jsonl.py`,
  `scripts/split_jfld.py`, `scripts/score_jfld.py`

---

## 6. マイルストーン

| マイルストーン | 到達条件 | 到達後に許可されること |
|---|---|---|
| M1 候補配管完成 | P4-105B/C 合格、4 seed 到達 | role candidate-dev 作成 |
| M2 役割候補成立 | P4-105D/E 合格 | role corpus の本格整備 |
| M3 安全な役割選択 | P4-106/107 合格 | fresh internal 作成・実行 |
| M4 構造候補成立 | P4-109で2操作以上が合格 | blind release candidate 固定 |
| M5 内部安全確認 | P4-108 合格 | blind-v4 一回実行 |
| M6 限定領域の根拠 | P4-110 合格 | pilot / release 判断 |

---

## 7. 全体の中止・方向転換条件

次のいずれかが起きたら、その場で作業を止めて原因と選択肢を報告する。

- 注釈者の初回一致が90%未満で、役割契約が安定しない
- 2回の独立データ tranche でも `oracle > rule-only` にならない
- selector が oracle gain の半分も回収できない、または1件でも壊す
- 改善が一つのテンプレート・一つの述語にしか出ない
- train と評価の semantic root / predicate / AST family overlap が見つかる
- 自己レビュー、評価からの語彙採掘、消費済み集合の再利用が必要になる
- 有料APIまたは大規模計算が必要になり、ユーザー承認がない
- 任意日本語85%の数字を出すために安全ゲートを緩める必要が生じる

この場合も、記号コアと `rule_only` は維持できる。失敗はプロジェクト全体の失敗ではなく、
その候補操作・データ設計・選択器を不採用にする根拠である。

---

## 8. Current status and next unit (2026-08-11)

M1, M2, and M3 are complete for the bounded role-candidate safety track.
The former v10 claim and failed v16/v17/v18 probes remain historical; their
holdouts cannot be reopened or retried.  The accepted M3 result is the fresh,
explicitly approved v19 one-shot recorded in §11.

```text
M1  structural candidate gate                 PASS
M2  clean-room role candidate reachability   PASS (72/72 oracle)
M3  real A/B selector safety                 PASS (approved v19 one-shot)
shipping configuration                        rule_only
```

The v16/v17/v18 probes used authenticated, versioned train/tune/holdout
artifacts, real `MorphologyEncoder` (A), a locally cached Japanese BERT
encoder (B), shared candidate sets and budgets, and one-shot receipts created
before holdout rows were read.  Their selector safety gates did not pass, so
they provide failure evidence only; they do not prove general Japanese
accuracy or authorize frozen/internal/blind evaluation.

The next unit is **semantic diversity and residual audit** on a new held-out
slice. Do not open consumed internal data or blind-v3. A selector change is
not authorized by this bounded result; it needs a separately approved,
semantically diverse evaluation and the same zero-break gate.

Required handoff evidence for the next unit: immutable input/gold hashes,
independent review metadata, split-overlap audit, role/capability balance,
one-shot receipt, per-seed content/logic/role metrics, gate reasons, and the
full offline test plus `git diff --check` result. Never overwrite historical
artifacts or use a frozen set as a tuning loop.

### 9. M3 correction after independent re-audit (2026-08-11)

The previous v10 M3 pass claim is withdrawn.  The v10 corpus had 210 rather
than 280 train rows and did not satisfy the template-frequency contract.  New
contract-compliant v16/v17/v18 probes were created, but their selector runs
did not pass: v16/v17/v18 have failed one-shot receipts, and none is an
accepted M3 measurement.  Those holdouts are consumed and cannot be retried.

M1 and M2 remain accepted.  M3 is **not complete** until a newly approved,
independently designed holdout is created and a single run satisfies the
three-seed zero-break and positive-gain gate.  No new holdout may be created
solely to chase the failed score without explicit review of the redesign.

The safe train/tune-only diagnostic run after v18 adds an important constraint
on that redesign.  A had a break-free threshold in all three seeds, but its
selected result was the unchanged baseline (28.57% on the 70-row tune).  B had
no break-free threshold in any seed: the best tune content was 92.86% with
four breaks (seeds 0/1), or 91.43% with four breaks (seed 2); the minimum break
count was 4/3/3.  This diagnostic did not open or consume a holdout.  It shows
that the current input-evidence gate is not sufficient for M3: the next
redesign must make candidate reachability and an explicit ambiguity/margin
gate safe before another one-shot measurement is authorized.

A diagnostic margin sweep (thresholds 0.30–0.9999, margins 0.00–0.30) did not
create a safe B point: the same four/three/four minimum breaks remained.  The
margin mechanism is therefore only a diagnostic experiment, not an accepted
selector change.

### 10. P4-107 redesign dry-run (2026-08-11)

The failure was traced to candidate generation, not model confidence.  A role
candidate for a later conclusion reused a subject that appeared only in an
earlier input clause.  `typed_candidates` now requires the normalized
predicate and the proposed value to share an input clause before producing a
relabel or injection candidate.  The regression is fixed by an offline test
covering the inherited-subject/conclusion case.

With that change, the existing v18 train/tune data (no holdout access) gives:

```text
arm/seed       selected tune content       break
A/0            100.00%                     0
A/1            100.00%                     0
A/2             97.14%                     0
B/0            100.00%                     0
B/1            100.00%                     0
B/2             98.57%                     0
```

The v19 generator was also audited in memory without writing files: 490 rows,
70 per role, 280/70/70/70 split, maximum template fingerprint count 9, zero
root/AST/predicate overlap across splits, protected-artifact reads 0, and
typed-candidate reachability 490/490.  These are redesign prerequisites, not
an M3 result.  A fresh holdout still requires explicit independent review and
approval, followed by exactly one receipt-protected measurement.

The v19 generator defaults to a no-write dry-run.  It refuses materialization
unless `--materialize --approve-new-holdout` are both supplied.

### 11. P4-107 v19 one-shot closeout (2026-08-11)

The user explicitly approved creation of the v19 holdout and one measurement.
The four artifacts were materialized once, authenticated by policy/boundary
commitments, and measured by the receipt-protected runner.  The holdout was
opened only after the receipt was claimed; no retry is permitted.

```text
v19 rows                         490 (train 280 / candidate-dev 70 / tune 70 / holdout 70)
rule-only holdout                20/70 = 28.6%
A, seeds 0/1/2                   70/70, 69/70, 70/70; fix 50/49/50; break 0
B, seeds 0/1/2                   70/70 each; fix 50 each; break 0
all seeds                        parse/validate/grounding 100%; gate open > 0
receipt/report                   complete / pass
```

M1, M2, and M3 are now accepted for this bounded role-candidate safety track.
This does not authorize `rule_only` replacement, frozen/internal/blind
measurement, or a claim about general Japanese accuracy.  The next task is a
new, semantically diverse held-out slice and residual audit; any production
selector change still requires a separate approval and the same zero-break
gate.

### 12. P4-109 M4 structural candidate closeout (2026-08-11)

M4 was executed as one bounded, receipt-protected measurement after explicit
approval. The scope was limited to two input-grounded structural operations:

```text
exception_priority  explicit exception marker -> exception + priority
quantification       explicit quantifier marker -> quantified query
```

The versioned v2 corpus contains 120 rows: 60 train, 14 candidate-dev, 12
tune, and 34 sealed holdout. The audit found 86/86 reachable targets, zero
root/AST-family/predicate overlap between train-side and candidate-dev, and 34
holdout rows authenticated from the boundary without opening their content
during the audit. The first v1 attempt is preserved as a failed preflight
artifact and is not used by the measurement.

Authoritative artifacts:
`docs/reports/v2-p4-109-structural-selector-v2.json` and
`docs/evaluation/receipts/structural-selector-holdout-v2.receipt.json`.

```text
holdout                         34
rule-only content               15/34 = 44.1%
rule-only logic                 22/34 = 64.7%
A seeds 0/1/2                   29/34 = 85.3%, fix 14, break 0 (each)
B seeds 0/1/2                   29/34 = 85.3%, fix 14, break 0 (each)
parse/validate/grounding        100% for every gated arm/seed
gate                            14 open / 20 closed
receipt/report                  complete / pass
```

This satisfies the bounded M4 exit condition: two structural operations have
an input-grounded candidate, oracle improvement, and three-seed positive gain
with zero break. It does not authorize changing the shipping configuration
(`rule_only`), claiming general Japanese accuracy, or opening
frozen/internal/blind data. The next work must test semantic diversity rather
rather than tune this synthetic slice further.

### 13. P4-108 M5 fresh internal safety closeout (2026-08-11)

P4-108 passed once on a new dataset hash. The historical 496-row internal
artifact was not reopened or reused. The fresh package contains 320 approved
rows with four-axis isolation against the train, existing-dev, and consumed
frozen boundaries:

```text
rule-correct denominator        300 / 320
rule-wrong cases                 20
conservative overrides           20
fixes                            20
breaks                            0
net gain                         +20
zero-break one-sided 95% bound   0.9936% (< 1%)
rejected alternatives             0
```

The release report is
`docs/reports/v2-fresh-internal-v2-release.json`. The receipt was atomically
claimed before scoring and remains present under
`docs/evaluation/internal-test-v3/receipts/`; its `claimed` state is the
consumed one-shot record. The report is aggregate-only and contains no example
inputs, IDs, gold JIR, or per-example failures.

M5 is **PASS for this bounded fresh-internal safety slice**. This does not
enable the conservative override in production: shipping remains `rule_only`.
It also does not authorize opening blind-v3 or running blind-v4 until the
fixed release candidate and its broader semantic coverage are reviewed. The
first v1 fresh-internal draft is retained as a failed preflight artifact and
is not an evaluation source.

### 14. P4-111 limited-domain benchmark (2026-08-12)

The next implementation target is the limited-domain benchmark described in
[`docs/limited-domain-benchmark.md`](limited-domain-benchmark.md).

```text
public anchor      JFLD (Japanese Formal Logic Deduction)
primary domain     synthetic equipment inspection / maintenance rules
main depth         D3
sanity / stress    D1_minus, D1 / D8
shipping           rule_only until independent zero-break evidence
```

JFLD's public test remains external-only.  The development slice must be split
by root example, canonical AST family, proof-tree family, predicate signature,
and template family; vocabulary-only replacement is not sufficient to prevent
memorization.  The first implementation must produce a manifest, JIR/AST/Trace
adapter, shortcut audit, and a shared scorer before any model comparison.

#### P4-111B — manifest準拠materialization（DONE / bounded）

`src/kotowake/v2/fld/materialize.py` と `scripts/materialize_jfld.py`、
`scripts/export_jfld_parquet.py` を追加した。既定はD3 validationで、manifestのサイズ・
SHA-256を検証してから取得・JSONL化する。external-onlyの`test`はコードで拒否する。
形式式として読めない行は推測せずquarantineへ隔離する。D3 validationの実測は
4,980 adapted / 20 quarantinedだが、意味族分割後のdev_evalは5件なので、モデル比較へ
は進まない。詳細は[`v2-p4-111b-materialization.md`](reports/v2-p4-111b-materialization.md)。

次は4深さのvalidationを統合した開発スライスの分布・分割可能性を監査する。

探索用に各深さ1,000行を統合したところ、`dev_eval=45`、意味族重複0だったが、
内訳は `D8=42, D3=3, D1=0, D1_minus=0` と偏った。よってこれはモデル比較へ使わず、
次はgroup isolationを保った深さ・ラベル・proof tree均衡のスライス設計を行う。

#### P4-111C — 均衡監査ゲート（DONE / balanced slice は未成立）

`src/kotowake/v2/fld/balance.py` と `scripts/audit_jfld_balance.py` を追加した。
これは行を移動するallocatorではなく、意味族隔離後の各splitについて、深さ（config）、
判定ラベル、証明木familyの分布を監査するfail-closedなゲートである。要求した層が
不足しても、漏洩を起こす再配置は行わない。

4深さ各1,000行の適応済み3,835行へ次の契約を適用した。

```text
dev_tune / dev_eval 必須深さ: D1_minus, D1, D3, D8（各1件以上）
必須ラベル: PROVED, DISPROVED, UNKNOWN（各1件以上）
証明木family: 2種類以上、最大family占有率 80%以下
```

結果は `dev_tune=45`、`dev_eval=45` の両方で `D3` と `D8` しかなく、
`D1` と `D1_minus` が両方とも0件だった。ラベルは3種類、証明木family数は
`dev_tune=36`、`dev_eval=40` で条件を満たした。したがって深さ層の不足により
ゲートは不合格であり、モデル比較へは進まない。次は意味族隔離を保ったまま、
不足する深さ・ラベル・証明木を含む新しい開発スライスを作るか、JFLDを評価集合に
せず設備点検用controlled corpusへ切り替える判断を行う。

#### P4-111D — 全validationでの実現可能性監査（DONE / JFLD dev sliceは成立せず）

D1とD1_minusについて、validation全件をquarantine付きで適応した。

```text
D1        4,960 adapted / 40 quarantined
D1_minus  4,199 adapted / 801 quarantined
```

この2深さを結合して意味族分割すると、9,159件が1つの連結グループになり、
`train=9,159`、`dev_tune=0`、`dev_eval=0` となった。D1は1グループ4,960件、
D1_minusは1グループ4,199件である。したがって、D1/D1_minusを含むdev_evalを
作れない原因はサンプル数ではなく、証明木・テンプレート・述語シグネチャを
split間で共有させない意味族契約そのものである。

分割器を緩めてD1/D1_minusをdevへ移すことは、評価の独立性を壊すため行わない。
P4-111のJFLD開発sliceはここで不成立と判定し、次はJFLDを公開外部アンカーに
留めたまま、設備点検用の独立controlled corpusを設計する。公開`test`、既存blind、
既存internalは開かない。

#### P4-111E — controlled maintenance corpus（DONE / corpus gateのみ）

JFLDの構造的制約を回避するため、JFLDとは別の
`kotowake-controlled/maintenance-v1` 生成器を追加した。
`src/kotowake/v2/fld/controlled.py` は、4深さ、3ラベル、20 proof families、
2表層variantを決定的に生成し、各行を既存のJIR/AST/logic/Trace adapterへ通す。
変換後の論理ラベル不一致は例外にして、黙って採用しない。

実測は480行で、`train=336`、`dev_tune=72`、`dev_eval=72`。両開発splitは
各深さ18件、各ラベル24件、proof family 6種類で、最大proof family占有率は
22.2%。overlapは0件で、balance/overlap gateはpassした。

これはテンプレートから機械生成した**開発用候補**であり、自然日本語の汎化性能や
製品性能を示さない。独立レビューと、表層型を増やした次版の確認が終わるまで、
モデル比較・出荷構成変更・JFLD公開testの取得には進まない。生成物は`data/`以下の
ローカルartifactで、履歴 corpusを上書きしない。

#### P4-111F — surface variant独立レビュー（DONE / mechanical reviewのみ）

表層variantを4種へ拡張した960行版を生成し、`controlled_review.py` と
`review_controlled_surface.py` で独立機械レビューを行った。レビュアは生成器を
呼ばず、入力表層から設備名・config・variantを抽出して検査する。

```text
train=672 / dev_tune=144 / dev_eval=144
variant counts: 0/1/2/3 各240
missing variant       0
duplicate surface     0
entity binding error  0
forbidden marker      0
overlap/balance       pass
```

これは表層構造と機械的な対応関係のレビューであり、意味保存を人間が確認した結果
ではない。自然日本語の汎化性能を主張せず、次に追加表層型の意味レビューと
`rule_only` baseline測定を別工程として行う。

#### P4-111G — controlled `rule_only` baseline（DONE / input compatibility failure）

P4-111Fの4variant・960行版について、現行の自然文→JIR規則層だけを、再計算した
`dev_eval` 144件へ適用し、基準値として記録した。gold JIR・formula・label・traceは変換器へ渡さず、
生成report / surface-review report / adapted JSONLをSHA-256で封印してから測定した。

```text
label accuracy       0/144 = 0.0%
content match        0/144 = 0.0%
logic result match   0/144 = 0.0% (applicable 144)
parse / valid        144/144
trace grounded       0/144
predicted questions  0/144
predicted labels     MISSING 144/144
```

これは論理コアの破損や一般日本語性能の測定ではない。現行converterがcontrolledの
「事実文\n仮説: 質問文」表層を質問として解釈できず、質問を一件も生成しなかったためで
ある。加えて、生成器の自然文とgold形式式は別経路で作られており、自然文からgoldの
述語・深さ・ラベルを一意に拘束する表層契約もまだない。機械的surface reviewは通っても、
converterとの意味的互換性やgold意味の回収可能性は保証しないことが露出した。詳細は
[`v2-p4-111g-rule-only-baseline.md`](reports/v2-p4-111g-rule-only-baseline.md)。

したがって、この`dev_eval`を使ったNN比較・学習・出荷構成変更は不承認とする。次は
P4-111Hとして、`dev_eval`を変更せず、`dev_tune`または別probeでconverter互換性を
独立に確認する。互換性が成立しない場合はcontrolled corpusをJIR/logic adapterの
構造テストへ戻し、自然文baselineの根拠にはしない。

#### P4-111H — natural-surface compatibility probe（DONE / mechanical-only）

`dev_eval`を変更せず、自然文と期待JIRを別々に明示した9件のprobeを追加した。
4つの事実・質問表層variant、2つの条件規則variant、真・偽・不明の小さな組を含む。
期待JIRのparse/validate、gold引数の表層traceability、発話行為、variant内semantic key
を独立機械検査し、converterには自然文だけを渡した。

```text
content match        9/9 = 100.0%
logic result match   9/9 = 100.0% (applicable 9)
parse / valid        9/9 / 9/9
questions generated  9/9
Trace grounded       9/9
conversion errors    0
```

不明結果のrendererがTraceを回答へ含めていなかった既存バグもこのprobeで検出し、
最小修正と回帰テストを追加した。probe自体は`mechanical_contract_only`であり、意味の
人間承認や一般日本語性能の証拠ではない。詳細は
[`v2-p4-111h-surface-probe.md`](reports/v2-p4-111h-surface-probe.md)。

次はP4-111Iとして、このprobeの意味を別レビューで承認し、同じ契約を設備点検向けの
新しい小規模`tune/probe`へ広げる。P4-111Gのcontrolled `dev_eval`は変更せず、NN比較・
学習・出荷構成変更には進まない。

#### P4-111I — probeの独立意味レビュー（DONE / 2026-08-14）

P4-111Hの9件を、期待JIRを派生処理へ渡さない独立表層認識器で再構成した。
4つの事実表層変種、規則、偽、不明を含む9/9が一致し、エラー0件だった。
詳細は[`v2-p4-111i-independent-review.md`](reports/v2-p4-111i-independent-review.md)。

#### P4-111J — 設備点検自然文probe v2（DONE / 診断用）

P4-111Hと重ならない設備語彙で24件のprobeを新規作成した。肯定事実、規則、否定、
不明を含み、train/dev_eval/frozen/internal/blindへは昇格していない。独立レビューは
24/24、エラー0件だった。詳細は[`v2-p4-111j-surface-probe.md`](reports/v2-p4-111j-surface-probe.md)。

#### P4-111K — rule-only baseline（DONE / probe限定）

probe v2へ自然文だけを渡して測定した。content、logic、parse、valid、質問生成、
Trace groundingはすべて24/24だった。これは限定文型の互換性確認であり、一般精度ではない。

#### P4-112/P4-113 — 残差・typed oracle監査（DONE / selector未認可）

24件の残差は全件`none`だった。typed candidateの候補数は平均25.2、最大64、oracleは
24/24でrule-onlyと同率だった。oracleがrule-onlyを上回らないため、3-seed selector訓練・
A/B採用・出荷構成変更は自動ゲートで開始しない。詳細は
[`v2-p4-112-113-surface-audit.md`](reports/v2-p4-112-113-surface-audit.md)。

この自動経路で確認できたのは、限定された設備点検文型の入力契約である。次に必要なのは、
同じ契約を保ったまま文型・語彙を増やした独立probeであり、probeの100%を製品精度へ
読み替えない。元のP4-111G `dev_eval`、frozen、internal、blindは引き続き変更・開封しない。
