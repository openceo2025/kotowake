# 限定領域ベンチマーク選定

作成日: 2026-08-12
状態: 採用方針

## 結論

KOTOWAKEの最初の限定領域は、**設備点検・保全手順の判定規則**とする。
公開ベンチマークの第一アンカーには、**JFLD (Japanese Formal Logic
Deduction)** を使う。

JFLDの公開テストをそのまま外部比較用に残し、別に設備点検語彙へ置き換えた
semantic-family-held-out 評価を作る。語彙を学習させること自体は許すが、
述語名や設備名の暗記だけで正解できないように、論理構造・証明木・テンプレート族を
分離して評価する。

この方針は、一般日本語の85%を目指す計画ではない。明示的な規則を入力し、
判定・根拠Trace・不足前提を返す、限定業務アシスタントの数値評価を作る計画である。

## なぜJFLDか

JFLDは日本語で、与えられた事実から仮説を証明・反証するための論理ステップを
生成させるベンチマークである。知識の正しさと論理の正しさを分離し、未知の事実、
複数段の推論、異なる推論規則、妨害事実を含める設計になっている。

公開資料:

- [JFLD論文 (ACL Anthology)](https://aclanthology.org/2024.lrec-main.832/)
- [公式コード・評価手順 (hitachi-nlp/FLD)](https://github.com/hitachi-nlp/FLD)
- [公式データセット (hitachi-nlp/JFLD)](https://huggingface.co/datasets/hitachi-nlp/JFLD)

公式データの深さ別構成は、基本確認用の `D1_minus` / `D1`、多段推論用の
`D3`、深い推論のストレステスト用の `D8` である。最初は `D1_minus` と `D1` を
入力層の診断、`D3` を主指標、`D8` を限界値の測定に使う。JFLDは日本語なので、
最初の評価で翻訳を挟まない。

JFLDは合成データであり、ランダムな語彙割当のため文として不自然な例が混ざる
可能性がある。したがって、JFLDのスコアを自然な業務文の品質とは解釈しない。
JFLDは「論理推論の外部アンカー」、設備点検語彙のスライスは「製品候補の評価」と
役割を分ける。

## 限定領域: 設備点検・保全手順

最初の語彙は、実在設備の安全判断を自動承認するものではなく、合成した判定規則に
限定する。例えば次のような構造である。

```text
事実: ポンプAの振動値は閾値を超えている。
規則: 振動値が閾値を超えているなら、運転を停止する。
質問: ポンプAの運転を停止する条件は成立しているか。
```

ここで測るのは、`振動値` や `ポンプA` の常識ではない。次の変換と推論である。

```text
設備名・状態・操作語
  → 述語、役割、否定、条件、例外
  → JIR / AST
  → 証明・反証・不明
  → Trace-groundedな日本語回答
```

法務・契約を第一領域にしない理由は、条文の解釈、版、権限、法的効果が論理形式
以外にも依存し、誤答の安全境界をこのプロトタイプで定義しにくいためである。
設備手順でも実運用の停止判断は人間承認を必要とし、当面は「判定候補」として扱う。

## 暗記を検出する評価契約

### 1. 外部比較用セットを触らない

JFLDのテストは、プロンプト調整、辞書作成、学習、失敗例のルール化に使わない。
公開テストは最後に一度測る外部比較用とし、現在の凍結評価と同じく、内容を開いて
開発データへ戻さない。

### 2. 語彙は分けるが、論理族も分ける

次の単位をまとめてから `train` / `dev_tune` / `dev_eval` / `frozen_eval` に割り当てる。

- `root_example_id`
- 正規化済み `ast_family_id`
- 証明木の形と深さ
- 述語シグネチャ
- テンプレート族

設備名や述語名だけを新しくしても、同じ証明木と同じ文型が出れば暗記に近い。
そのため、語彙分離は必要条件だが十分条件ではない。`dev_eval` では、論理構造、
証明木、テンプレート族、述語シグネチャの重複をゼロにする。

### 3. 表面ショートカットを潰す

- `proved / disproved / unknown` の件数を均衡させる。
- 仮説の長さ、事実数、否定語、特定助詞とラベルの相関を監査する。
- 同じ論理式に対して、エンティティ・述語・語順・妨害事実を独立に変える。
- 真偽を反転した対になる問題を作り、表面語が同じでも答えが変わることを確認する。
- `label-only`、`hypothesis-only`、キーワード規則、既存 `rule_only` を対照群にする。
- モデルが「不明」を証明済みとして答えた割合を、通常の正解率と別に記録する。

### 4. 何を数値にするか

最低限、次を同じデータ契約から算出する。

| 指標 | 意味 |
|---|---|
| 3値判定 accuracy | 証明・反証・不明の最終判定 |
| unsafe false-positive rate | 不明や反証を証明済みと断定した割合 |
| proof / Trace fidelity | 正しい最終値だけでなく、根拠ステップも正しい割合 |
| JIR parse / validate rate | 入力候補が型付きIRに到達した割合 |
| predicate accuracy / role F1 | 述語と助詞役割の入力層精度 |
| logic-result accuracy | ASTを論理エンジンへ渡した後の結果一致 |
| depth別 accuracy | `D1_minus`, `D1`, `D3`, `D8` の劣化 |
| unknown / negation / distractor別 | 不明、否定、妨害事実への耐性 |

最終的には、次の順で報告する。

```text
入力文
  → parse / validate
  → predicate / role
  → canonical AST
  → logic result
  → proof / Trace
  → final answer
```

最終判定だけが上がり、Trace fidelityやunsafe false-positiveが悪化する改善は、
製品改善とはみなさない。3 seed の平均だけでなく、seedごとの値、95%信頼区間、
対照群との差を残す。

## ベンチマークの役割分担

| セット | 言語 | 役割 | 採用時期 |
|---|---|---|---|
| JFLD `D1_minus` / `D1` / `D3` / `D8` | 日本語 | 主アンカー。多段演繹、未知、妨害、証明 | 最初 |
| JSeM | 日本語 | 量化・否定・含意などの表層意味現象の補助検査 | JFLD後 |
| Jamp | 日本語 | 時制・時間関係の一般化検査。表層相関を避ける設計の参考 | 時間表現を実装した後 |
| FOLIO / P-FOLIO | 英語 | より自然な文章と長い証明の二次検査 | 翻訳層の後 |
| ProofWriter | 英語 | 既存の合成規則推論との回帰比較 | 任意の回帰試験 |

JSeMとJampは日本語だが、JFLDのような証明Traceの主ベンチマークではない。
FOLIOやProofWriterを翻訳して使う場合も、翻訳文を唯一の正解根拠にせず、原文の
形式論理・ラベル・証明を正とする。

## 実装順序

次のP4-111を新しい作業単位とする。

1. JFLDの選択スナップショット、ライセンス、sha256、splitをmanifestに固定する。
2. JFLDの事実・規則・仮説・proofをKOTOWAKEのJIR/AST/Traceへ変換する。
3. `設備点検・保全手順` の語彙辞書を別パッケージとして作り、公開テストとは混ぜない。
4. root / AST family / proof tree / template のgroup splitと、ショートカット監査を実装する。
5. `rule_only`、候補生成、Trace-grounded rendererを同じ scorerで測る。
6. まず小規模な `dev_eval` と3 seedで測り、問題がなければJFLDの外部テストを一度測る。

P4-111ではモデルの大型化、JFLDテストの学習利用、一般日本語の性能主張、実設備への
自動操作を行わない。出荷構成は、独立した評価で正の改善とzero-breakを確認するまで
`rule_only` のままとする。

## 再現性と境界

- `examples/v2_eval_phaseA.jsonl` は従来どおり不変である。
- 公開データの取得物は、元URL、commitまたはrevision、sha256、ライセンスを記録する。
- 既存の内部・blind成果物を新しいJFLD評価へ流用しない。
- 生成・翻訳・判定を同じモデル・同じセッションで完結させない。
- 新しい候補は一行一候補、完全なprovenance、独立レビューを要求する。
- 「公開テストで高得点」は、限定領域で安全に自動確定できることを意味しない。

## P4-111A 実装済みの評価配管

2026-08-12時点で、pilotの数値を作るための最小配管を実装した。

- `data/benchmarks/jfld/manifest.json` はJFLDのrevision、FLD-corpusのrevision、
  CC-BY-4.0、4設定×3 splitのParquet LFS SHA-256とサイズを固定する。
  `test` は `external_only_splits` として記録し、開発データへ戻さない。
- `src/kotowake/v2/fld/formula.py` がJFLDの形式式を解析し、
  `adapter.py` が式ノードを真偽命題と定義規則へ下げて、既存のJIR→AST→論理エンジン→Traceへ接続する。
  JFLDの `world_assump_label` はgoldとして保持し、変換後エンジンとの不一致は
  `conversion_issues` に残す。
- `split.py` は root、正規AST、証明木、テンプレート、述語シグネチャ、正規化入力を
  Union-Findで束ね、source `test` を含む連結成分全体を `frozen_eval` に固定する。
  分割不能なほど大きな意味族ができた場合も、漏洩を許さず監査結果として残す。
- `scorer.py` はラベル、意味比較したlogic result、JIR parse/validate/content、
  Trace fidelity、Trace-grounding、unsafe false-positive rateを同じ契約で集計する。

ローカルにParquetを置かず配管だけを監査するには次を使う。

```text
python scripts/jfld_manifest.py --allow-missing --format json
```

JSONLへ変換した後の再現手順は次の通り。

```text
python scripts/adapt_jfld_jsonl.py --input rows.jsonl --output adapted.jsonl --config D3 --split validation
python scripts/split_jfld.py --input adapted.jsonl --output-dir split --report split-audit.json
python scripts/score_jfld.py --gold adapted.jsonl --predictions predictions.jsonl --format json
```

Parquetの取得・変換自体はoptional dependencyを新たに必須化しない。取得元と
sha256はmanifestで固定し、Parquetから取り出したJSONLをアダプタへ渡す境界で
materialization監査を行う。

## P4-111B: manifest準拠のmaterialize入口

P4-111Aの次の単位として、`src/kotowake/v2/fld/materialize.py` と
`scripts/materialize_jfld.py` を追加した。既定では `D3/validation` だけを対象にし、
次の境界をコードで固定する。

- manifestにない設定・splitは拒否する。
- `external_only_splits`（現在は `test`）の取得を拒否する。
- URLはmanifestの値だけを使い、任意URLを受け付けない。
- 一時ファイルへ保存し、サイズとSHA-256の両方を検証してから原子移動する。
- 既存ファイルが正しければ再利用し、改竄・不一致ファイルは上書きしない。

PowerShell / Codexからの実行例:

```powershell
wsl.exe -d Ubuntu-22.04 --cd /mnt/c/dev/kotowake -- .venv/bin/python scripts/materialize_jfld.py --config D3 --split validation
```

公開 `test` は引き続き外部比較用であり、開発用JSONL・辞書・学習・調整へ戻さない。
次の作業は、取得した `D3/validation` をアダプタへ渡し、変換問題と意味族分割を監査する
ことである。Parquet本体はリポジトリへコミットしない。

Parquet読込はコアの必須依存にせず、必要なときだけ次の任意依存を使う。

```bash
.venv/bin/python -m pip install -e ".[benchmark]"
```

変換CLIの `--limit` は探索用サンプルを作るためだけに使う。正式な評価集合では
入力行を省略せず、quarantine件数と全件ハッシュを記録する。

## P4-111C: 意味族分割後の均衡監査

意味族を同じsplitへ置く安全境界と、深さ・ラベル・証明木を均衡させることは別の
条件である。`src/kotowake/v2/fld/balance.py` と
`scripts/audit_jfld_balance.py` は、分割結果を変更せずにこの分布を監査する。
不足層がある場合は終了コード2で止まり、評価集合に合わせた再配置はしない。

4深さを各1,000行ずつ探索的に統合した3,835 adapted rowsでは、意味族重複は0件だが、
`dev_tune=45` と `dev_eval=45` はともに `D3` / `D8` のみで、`D1` / `D1_minus` が
0件だった。ラベル3種と証明木family数（36 / 40）は条件を満たしている。従ってこの
スライスはモデル比較へ使わず、不足深さを含む新しい意味族を追加するか、独立した
controlled corpusへ切り替える。

## P4-111D: JFLD validation全件での実現可能性監査

D1（4,960 adapted / 40 quarantined）とD1_minus（4,199 adapted / 801 quarantined）の
validation全件を、同じ意味族隔離契約で再分割した。9,159件が1つの連結グループに
なり、`train=9,159`、`dev_tune=0`、`dev_eval=0` となった。従って、D1/D1_minusを
含む開発評価集合はJFLD validationから安全には作れない。

分割契約を緩めて数値を作ることはしない。JFLDは公開外部アンカーに留め、次は
設備点検・保全向けの独立controlled corpusを、4深さ・3ラベル・複数proof tree・
複数表層型の設計から作る。新しいcorpusも生成後に同じoverlap/balanceゲートを通す。

## P4-111E: controlled maintenance corpus

JFLDとは別に、`kotowake-controlled/maintenance-v1` の決定的生成器を追加した。
4深さ（D1_minus/D1/D3/D8）、3ラベル、20 proof families、2表層variantから480行を
作り、既存のJIR/AST/logic/Trace adapterを通してから意味族分割した。

```text
train=336 / dev_tune=72 / dev_eval=72
各dev split: 各深さ18、各ラベル24、proof family 6
overlap=0、balance=pass
```

これはテンプレート生成の開発用候補であり、自然日本語の汎化性能を測るものではない。
独立レビューと追加表層variantの確認後にのみ、限定的なbaseline測定へ進む。生成物は
`data/benchmarks/controlled/`に置き、既存のJFLD・blind・internal artifactは変更しない。

## P4-111F: surface variant独立レビュー

表層variantを4種へ拡張した960行版を、生成器を呼ばない機械レビュアで検査した。
設備名・config・variantの対応、variantの欠落・重複、禁止語、空文を確認し、すべて
問題なしだった。overlap=0、balance=passである。

このレビューは表層構造の機械検査であり、意味保存を人間が確認したものではない。
従って、自然日本語性能の主張やNN評価にはまだ使わず、次に意味レビューを行う。

## P4-111G: controlled `rule_only` baseline

4variant・960行版の再計算済み`dev_eval` 144件へ、現行の自然文→JIR規則層だけを
適用して基準値を記録した。入力だけを変換器へ渡し、gold JIR・label・traceは変換時に参照して
いない。入力3つのartifactはSHA-256で封印し、train / dev_tune / 公開JFLD test /
既存frozen・internal・blindは測定していない。

```text
label/content/logic     0/144
parse / valid            144/144
predicted questions     0/144
predicted labels        MISSING 144/144
trace grounded          0/144
```

現行converterが「事実文\n仮説: 質問文」のcontrolled表層を質問として解釈できず、
自然文の意味性能を測れる入力になっていなかった。さらに自然文の表層とgold形式式は
別経路で生成され、自然文からgoldの述語・深さ・ラベルを一意に回収する契約もない。
これは論理コアの性能ではなく、P4-111Fの機械的表層レビューと自然文→JIR意味契約の
間にある未検査の境界である。
詳細は[`v2-p4-111g-rule-only-baseline.md`](reports/v2-p4-111g-rule-only-baseline.md)。
この集合を使ったNN比較・学習・出荷構成変更は不承認とし、次は`dev_eval`を変更せず
converter互換性を`dev_tune`または別probeで確認する。

## P4-111H: natural-surface compatibility probe

`dev_eval`を変更せず、自然文と期待JIRを明示的に対にした9件の独立probeを作った。
converterへ渡したのは自然文だけで、期待JIR・logic resultは採点時だけ参照した。

```text
content match        9/9
logic result match   9/9 (applicable 9)
parse / valid        9/9 / 9/9
questions / grounded 9/9 / 9/9
```

このprobeで不明結果のTrace-grounding欠落も検出・修正した。ただしレビュー状態は
`mechanical_contract_only`で、9件の成功は狭い文型の互換性を示すだけである。意味の
独立承認後に新しい設備点検probeへ広げるまで、controlled `dev_eval`の自然文評価や
NN比較には使わない。詳細は[`v2-p4-111h-surface-probe.md`](reports/v2-p4-111h-surface-probe.md)。

## P4-111I〜P4-113: 自動進行ルートの結果

P4-111Hの9件は、期待JIRを派生処理へ渡さない独立表層認識器で再レビューし、9/9一致、
エラー0件となった。さらに新しい設備語彙で24件のprobe v2を作成し、独立レビューを
24/24で通過させた。

probe v2のrule-only測定は次のとおりである。

```text
content / logic       24/24 / 24/24
parse / valid          24/24 / 24/24
questions / grounded  24/24 / 24/24
conversion / pipeline  0 / 0
```

残差監査では24件すべてが`none`だった。typed candidate oracleも24/24でrule-onlyと
同率だったため、selector訓練やNN出荷採用へは進んでいない。これは限定された自然文
契約の確認であり、一般日本語精度・製品精度・frozen/internal/blindの結果ではない。
