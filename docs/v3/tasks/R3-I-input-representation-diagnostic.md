# R3-I — 入力表現の学習診断（train / dev_tune限定）

- 版: `r3i-input-representation.1`
- 起点: `c917251`
- 日付: 2026-09-29
- 状態: **MEASURED / 事前登録screenは HOLD** —
  [結果](R3-I-input-representation-diagnostic-result.md)

## 実装レビューと実行の記録

2026-11-15、実装担当から独立したレビュア（設計・期待値の著者ではない）が契約・コード・テストと
事前検証を確認し **GO** を判定した。レビュー前に実行不能欠陥を1件修正している。`runner.py` の
dev_tune予測呼び出しが `arm` の位置に出力pathを渡して引数1つ不足となり、12 jobの学習完了後に
TypeErrorで停止する状態だった。これはR3-F run-1をUNMEASUREDにした欠陥と同じ種類である。
修正に加え、内部全呼び出しのsignature bindとimport解決を検査する回帰テスト、および
dev_tune partitionのarm/split記録を検査するテストを追加した。レビュアはcross-module・間接呼び出しを
含む120箇所のbindを再監査し問題0件、さらに学習ループ以外の全phaseを実データ480/96行×4 armで
実行して例外・直列化不能値・データ依存assertion違反なしを確認した。非致命指摘9件のうち
`inventory_completion_rate` の定義、`edge_binary` の真陰性加算、CUDA非決定性の3件を結果文書へ反映した。

run-1は2026-11-15に一度だけ実行し、12 job全てが `stop=max_updates` で完走した。
主指標は3 seedすべてで正だったが、route vetoが3 seedで成立したためscreenは規定どおりHOLD。

## 設計レビュー記録

2026-09-29、`r3i_design_review`が設計契約を独立確認しAPPROVED。承認前に直した点は、R2 manifestのcaller-pinned SHA、armごとのslot→意味ラベル再対応、単一primary contrast/metricと全3回答routeのveto、資源上限、seedごとのjob順。レビュー担当はsplit本文・保護評価を読まず、編集・学習・測定をしていない。この承認は設計のみで、実装・テスト・run結果の承認ではない。

## 1. 問いと範囲

R3-F v3では、引用値を隠して出現位置から復元する局所読取器が、既知の合成文型上で改名介入とR2文書復元に成功した。R3-Iでは、その表現がR3全体の小世界学習（名前割当・有向辺・質問・回答）でも有効かを、R2の`train`と`dev_tune`だけで診断する。

この実験は入力表現の診断であり、未知文型への汎化、製品性能、研究仮説全体の受理を判定しない。`dev_eval`、frozen、blind、internalその他の保護評価は読まない。R3既存`run-1`、R3-F各run、R2成果物を変更・上書きしない。

**事前の設計上の注意:** 現行`encode_text()`は個体識別呼称をUnicode順に並べる。この順序が値に依存するまま引用値だけを隠すと、スロット順から値由来の情報が残り、OPAQUE条件の解釈を曖昧にする。そこで旧方式を対照に残し、表現比較用の3 armは値と無関係な出現順でスロットを揃える。

## 2. 固定データ・許可境界

- 正本は `data/v3/r2/v2/`。呼出側固定manifest SHA-256は
  `6fcb0aa7e5350de85198106a3244cf6149c4cdaddc46c1cc79f5f12bf88ad214`。
- 読み込むsplitは`train` 480行 / 40世界族と`dev_tune` 96行 / 8世界族だけ。既存の`load_split()`を使い、信頼済みSHAとpurposeを指定する。
- 3 seed（0,1,2）。R2 `SPEC`のモデル、六損失、AdamW、batch、500 updates、学習行順、温度/回答閾値の候補、推論routeを変えない。各arm・seedを同じ初期state・同じbatch列でゼロから学習する。
- 比較用に新run identity `r3i-input-representation.1/run-1`を使い、既存成果を再利用・改変しない。全予測を保存してからdev_tuneのgoldで採点・校正する。
- forward入力は`text`から作るtokenとpool maskだけ。`world`、`query`、`gold`、`family_id`、`variant`はforwardへ渡さない。`family_id`/`variant`は予測保存後の集計に限る。dev_tune上の校正・指標は同じ少数split上の診断値であり、独立汎化評価ではない。
- 新規編集範囲: `src/kotowake/v3/r3i/`, `scripts/r3i_*.py`, `tests/v3/test_r3i_*.py`, `data/v3/r3i/`, 本カード・結果報告、および`docs/v3/tasks.md` / `docs/v3/README.md`の状態同期。既存R3/R3-F/R2/M0/M1/v2実装・データは変更しない。

## 3. 比較arm

全armで同じ`MeaningModel`、目的関数、optimizer、教師情報、モデル初期値、seed、batch順を使う。既存R3学習器を新namespaceから読み取り専用で再利用し、architecture/head/lossは変えない。

| arm | byte列 | entity slot順 | 目的 |
|---|---|---|---|
| `LEGACY_RAW_SORTED` | 原文そのまま | 現行どおりUnicode順 | 既存R3入力経路の再現対照 |
| `RAW_FIRST_SEEN` | 原文そのまま | 入力中の初出順 | 値に依存しないslot順でのRAW基準 |
| `OPAQUE_LENGTH_PRESERVING` | 引用内部の各UTF-8 byteを`_`へ置換。byte数・後続位置を維持 | `RAW_FIRST_SEEN`と同一 | 引用字面の除去効果を、列長を保って測る |
| `OPAQUE_SHORT` | 引用内部全体を出現ごとに1 byte `_`へ置換 | `RAW_FIRST_SEEN`と同一 | F方式の短縮を含む表現パッケージを測る |

引用符と引用外byteは変更しない。出現順・byte span・元の値の対応表をsidecarに保持し、各引用出現を同一文内の元値グループへ結び直す。匿名化armのforwardには元の文字列や値の長さを渡さない。グループ同一性は原文中の厳密な文字列一致で作るが、その値文字列自体はモデル入力に含めない。NFKC等の表記正規化は行わない。

**slotと教師信号の対応契約:** 各armの`TextInput.labels[j]`が、そのarmのentity slot `j`の意味上の個体ラベルを表す唯一の対応表である。名前割当、edgeの両軸、anchor、focusのtargetは、各armについて元行の意味ラベルから毎回再計算し、別armのslot indexを流用しない。decode後は必ずslotを`labels[j]`へ戻してからgoldとの意味比較を行う。名前slotは全armで宣言順のまま固定する。したがって、slot順変更は表現だけを変え、個体・役割・教師信号を変えない。この契約を順序の異なる合成例でtargetとpredictionの正準化不変条件としてテストする。

この診断は、引用境界と同一引用文字列の完全一致による共参照を与える字句前処理を前提とする。共参照解決を学習した結果とは主張しない。

`LEGACY_RAW_SORTED`対`RAW_FIRST_SEEN`はslot順の差、`RAW_FIRST_SEEN`対`OPAQUE_LENGTH_PRESERVING`はbyte列長とpool spanを保った文字内容の差、`OPAQUE_LENGTH_PRESERVING`対`OPAQUE_SHORT`は文字byte数を圧縮する表現パッケージの差を診断する。短縮armは列長・後続位置・pool範囲が同時に変わるため、その差を「長さだけ」の因果効果とは呼ばない。

## 4. 固定実行・保存

- 12 job（4 arm × 3 seed）を逐次実行。R2 `SPEC`の500 update等を厳守し、同一seedの全armで初期state hash・batch-index列hashを一致させる。モデル初期化/学習順はarm順に依存させない。
- 実行順は開始前に次で固定し、途中で並べ替えない。seed 0: `RAW_FIRST_SEEN`, `OPAQUE_LENGTH_PRESERVING`, `OPAQUE_SHORT`, `LEGACY_RAW_SORTED`; seed 1: `OPAQUE_LENGTH_PRESERVING`, `OPAQUE_SHORT`, `LEGACY_RAW_SORTED`, `RAW_FIRST_SEEN`; seed 2: `OPAQUE_SHORT`, `LEGACY_RAW_SORTED`, `RAW_FIRST_SEEN`, `OPAQUE_LENGTH_PRESERVING`。
- checkpointは各job終了時に保存する。全12 checkpointのcommitmentが揃うまで`dev_tune`推論・gold採点・校正を開始しない。
- 資源上限は次のとおり固定する。各jobの学習はR2と同じ**壁時計1800秒または予約VRAM 8 GiB**の先着で打ち切り、12 job全体の学習時間合計は**21600秒**まで。ホストRAMはプロセスpeak RSS **8 GiB**を上限とする。推論は1入力あたり**30秒**、全推論の累積時間は**1800秒**まで。CLI開始から全成果物確定までの総壁時計は**28800秒（8時間）**までとする。学習時間はjob開始から最終checkpoint保存まで、推論時間は最初のpredict callから最後のprediction file flushまで、総壁時計はCLI開始からreport/failure artifact flushまでを測る。上限に達したら部分結果を保存して停止し、時間・メモリを追加しない。独立レビューはこれら固定値を含む契約全体を承認する。
- 推論入力が時間・VRAM上限、OOM、非有限値、またはその他の理由で不完全になった場合、その行を含む現在partitionの部分予測（保存行数・期待行数・停止理由付き）を直ちに永続化し、run全体を失敗・非再開として停止する。後続入力を続行して不完全結果を成功扱いしない。
- job順は固定したarm/seed順ではなくseedごとのarm順を事前に固定し、全armの初期stateとbatch列のhash一致を検査する。失敗時はfailure artifactに記録し、同じrunを再始動しない。
- 対象入力はtrain 480とdev_tune 96のみ。train予測とdev_tune予測をarm/seedごとに全件保存してから、gold-dependent metricを計算する。
- source、契約、R2 manifest、読み込んだsplit bytes、各checkpoint、batch列、予測、最終reportのSHA-256を保存する。ローカルcheckpoint/run artifactはGitへ入れない。

## 5. 指標と判断方法

主診断を、seed・split別に報告する。

- lexical inventory完了率、entity-name割当精度
- directed-edge precision / recall / F1と完全一致
- whole-world exact（全名前割当と全有向辺）
- anchor / focus / hops各headの精度、gold program reachability
- direct / top1 / mixtureのcoverage、回答内誤答、answer accuracy、不要確認、必要確認の見逃し
- NLL / Brier、適用分母、未完了数、保持質量、counterfactual/invarianceのペア指標
- family単位のpaired差（dev_tuneは8族）。各seed・armについて、各familyの12行での`world_exact`率を計算し、同seed・同familyの`OPAQUE_LENGTH_PRESERVING - RAW_FIRST_SEEN`差を出す。各seedで8 family差を等重み平均し、seed別と3 seedの記述平均を報告する。3 seedや96行を独立した世界数として扱わず、有意差・信頼区間・安全保証を主張しない。
- update時間、総時間、peak RAM/VRAM、推論latency、token/byte処理量、artifact hash。

`LEGACY_RAW_SORTED`と`OPAQUE_SHORT`は副次的・記述的比較に限定する。事前登録する唯一の主比較は`OPAQUE_LENGTH_PRESERVING`対`RAW_FIRST_SEEN`、唯一の主指標は上記の8-family等重み`world_exact`差である。探索継続候補とする条件は、family平均差が**各3 seedすべてで正**であり、かつ各seedのdev_tune校正後に、R3の全出力route（`direct`、`top1`、`mixture`）それぞれについて、`RAW_FIRST_SEEN`に対しcoverageが低下せずselective errorが増加せず、両representationとも各routeで少なくとも1回答をcommitしていること。条件未達・分母ゼロ・閾値不成立はすべてHOLD。gold-program reachability、他arm、その他の指標が主指標に代わることはない。これは小標本dev_tune内の多重選択を避けるための探索スクリーニング規則であり、改善の確証・統計的有意性・独立汎化・採用承認を意味しない。副次指標で悪化があれば明記し、次の契約へ進む前に理由をレビューする。

どのarmが最も良かったかを見て同じrun内で再訓練、データ改変、閾値追加、seed追加をしない。次の一般化判断は別契約・独立レビュー・明示された評価権限の下で行う。R3-F/G/Hの固定runを再測定せず、R4/R5や製品変更へ自動進行しない。

## 6. 完了条件

1. 既存R3 source/spec/R2 manifestの固定identityを照合し、`dev_eval`等へアクセスしない。
2. 4 armの変換、entity co-reference mask、初出slot順、復元の不変条件をoffline testで固定する。
3. gold/world/query/family情報がforwardに入らないこと、予測保存前にgold採点しないことをテストする。
4. 同seed間の初期値・batch列一致、全checkpoint保存前の評価禁止、既存run拒否、非有限/OOM/時間上限/failure保存をテストする。
5. 設計・実装・期待値から独立した担当が契約/コード/テストと保存済み結果をレビューする。
6. 12 jobを一度だけ実行し、失敗も含めて結果を固定する。保護評価は未参照。
7. 対象テストと公式WSL2全体pytest、許可path、`git diff --check`に合格する。
8. 実測・限界・判断を報告し、意図したファイルだけコミットする。

このカードはR3-Iの実験契約であり、モデル性能が良くなるという期待値ではない。実装・学習開始前に設計レビューを得て、実装後にも別担当レビューを完了させる。
