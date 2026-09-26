# R3-F — 不透明な引用値の分離と改名不変性

契約: `r3f-opaque-identifiers.2` / 設計日2026-09-27。
状態: **FAILED_ONE_SHOT / 1回限りrun失敗・再実行禁止**。
起点HEAD `116cb41`、R3-E実装・報告commit `c4e9a71`を下記SHAで参照する。
本版はv1の独立レビュー後に判明した候補順リークとarm間不整合を修正した設計版。
v2設計は独立承認済み。実装とcorpus-1生成は完了。固定run-1は全学習完了後、最初のRAW文書復元時にimport errorで停止した。測定不成立であり、再実行しない。

独立設計レビュー: **v2設計 APPROVED**（別レビューagent、2026-09-27）。RAW/OPAQUEの同一初期state・batch列・出現順mask、tieのgate分離、実行順・資源計測、F失敗後のG/H oracle診断境界を確認済み。実装後の独立コード/結果レビューは別途必須。

実装前の実行条件明確化（2026-09-27）: 実装レビューで計測時計の境界とtie gateの対象に曖昧さが指摘された。数値・データ・合否閾値は変えず、下記§5・§6を明確化した。この明確化を含む最新実装は独立再レビューで **APPROVED**。レビュー担当は時間計測、tie範囲、GPU前の拒否テスト、予測保存順を確認し、学習・推論・測定は行っていない。

事前検証: 対象テスト58 passed、公式WSL2全体テスト2434 passed / 2 third-party warnings、`git diff --cached --check` 合格。

run-1結果は[R3-F結果報告](R3-F-opaque-identifiers-result.md)。6件の学習とcheckpoint保存は完了したが、文書復元に入るところで`ModuleNotFoundError: kotowake.v3.r3f.worlds`により停止。最終評価/summary/gateは未完了。run-1・review.json・checkpoint・部分予測は変更せず保全し、このカードの§7に従い再試行しない。修正を含む新runには新しい版・新しい独立レビュー・所有者の別承認が必要。

## 1. 判断と仮説

[R3-E結果](R3-E-local-facts-result.md)はtrain/dev224/224だがR2文書0/48、全3seed。
独立結果照合では、標準語順の全事実で引数順序が合い、Name/Owns種別が崩れていた。
これを「文章が長いから」「1文字が原因」「論理コアが不可能」と断定しない。

今回の仮説は **不透明な識別呼称・名前値をニューラル入力の文字内容/長さから分離すれば、
この限定文法の関係種別と役割を、改名に左右されず同じ固定予算で学習・復元できる** である。
実装判断は、語彙拡張・訓練延長ではなく、引用内部だけの抽象化を一度比較すること。

診断条件と学習条件の両方をこのカードで先に固定する。
診断結果を見てmarker、モデル、予算、データ、合否基準を選び直さない。
これはR3本体の三方式比較でも、自然日本語の新文型汎化の試験でもない。

## 2. 比較方式 — 変更点は引用内部の表現だけ

| arm | 入力表現 | 学習 |
|---|---|---|
| RAW | 元UTF-8 byte列と、元text上の左からの引用出現span | 新規3seedを固定条件で学習 |
| OPAQUE | 引用内部を全て同じ1byte `0x5f`（ASCII `_`）に置換 | RAWと同じ初期state・データ順・損失・2000更新で新規3seed |

`FactModel`のアーキテクチャはEから読み取り専用で再利用し、611,745パラメータを保持する。
byte語彙259、幅128、位置2048、2層/4head/FF256、ReLU/postnorm/dropout0、
本文平均128＋2引用平均各128＋述語embedding16、共有400→128→GELU→1の4候補採点。
両armともR3-F内で同じ初期stateから新規学習する。R3-Eの既存checkpointは主比較に再利用しない。
両armで引用mask・候補のslot 0/1を元textの左からの出現順に統一する。
唯一の処置差は引用内部のbyte内容と、それに伴う入力長/後続位置の変化である。
学習するのは関係の種類と方向。助詞/述語の手書き正解規則はモデルの実行経路に置かない。

## 3. 入力境界と可逆な対応表

適用対象はEと同じ、肯定単一事実Name/Owns、異なる非空引用値2個・各1回だけ。
「犬」「哺乳類」等の一般概念語を自動的に不透明化する機能ではない。
同名の二出現、否定、省略、照応、条件、質問理解は対象外。
構造的な引用検査は否定・未知文型の意味的安全判定にはならない。

処理順を固定する:

1. 元textだけでEの引用/改行/長さ契約を検証。元入力2048token超過も拒否し、短縮で救済しない。
2. 元の左からの引用出現を0/1とする。元文字列・元char/byte span・出現番号をsidecarへ保存。
3. 引用の内部spanだけを `_` 1byteへ置換し、引用符と外の日本語はbyte単位で保持。
   全文の文字列置換は禁止。引用外の同じ文字を消してはいけない。
4. 各armの引用mask・候補slotは、引用値に関係なく左からの出現順で0/1とする。
   OPAQUEの二つの `_` は同じ値の一対象ではなく**異なる二出現**としてmaskを作る。
   Eの `candidates(text)` は呼ばない。同値2個を拒否し、Unicode順でspanを並べる関数だからである。
5. 候補の並びに引用値・Unicode順・文字長を使わない。
   元text上の左からの出現番号だけで固定し、
   `Name(0,1),Name(1,0),Owns(0,1),Owns(1,0)` とする。
   各候補の項maskは出現番号→正規化後spanの対応から作り、goldも同じ出現番号へ移送する。
6. NN forwardの入力特徴は各armのtoken/本文mask/左から順の引用maskだけ。
   OPAQUEでは元文字・元長さ・元絶対位置・source IDを特徴として渡さない。
   goldは教師ラベルとしてlossにだけ使い、forward入力へ渡さない。
   名前の復元は予測候補のpointerをsidecarで元文字へ戻すだけ。

これは記憶した人名IDや「主体用marker」を作る方式ではない。両引用で同じmarkerを使う。
entityとname_valueの型は予測述語の役割に保持し、同じ文字列だから同じ型とはしない。
文書をまたぐ結合は復元後の厳密文字列一致と出典で行い、Eの競合保持規則を変えない。

### 保証する不変性

引用値だけの全単射改名πについて、正規化後token列と出現番号ベースの候補順は不変で、
項mask/goldの意味対応は出現番号を保つ。したがって
`P(π(candidate) | π(text)) = P(candidate | text)` を目指す。
これは設計した改名同変性であって、ニューラルネットが自力で未知語の意味を学んだ証拠ではない。
arm間・改名間の比較はcandidate indexや引用値順の等値ではなく、
`(predicate, arg1_occurrence, arg2_occurrence)` で整列する。
Unicode順逆転はこの整列が値の辞書順に依存しないことを検査する介入条件である。

比較用の正準keyは `(predicate, arg1_occurrence, arg2_occurrence)`、出現番号は左から0/1。
このkeyで4候補のlogit/確率・gold・予測を検算・整列する。両armの候補slotも同順だが、採点はslot番号だけに依存させない。

## 4. データ・診断条件（新しい正解の手動注釈なし）

学習はE `corpus-1/train.json` 224行のみ。重複排除して学習頻度を変えない。
Eのgold値を原文の引用出現へ厳密一致で写像し、R3-F専用の(predicate, occurrence, occurrence)教師を作る。
二つの引用値が一意に出現へ写らない行はfail closedし、E資料は変更しない。
元devはE `corpus-1/dev_tune.json` 224行。新holdoutとは呼ばない。
追加診断は元devの各行について、最初の引用値u、次のvを次の8通りで改名する:

- Lを1,2,4,8の順とする。
- forward: u→`ア`をL回反復、v→`オ`をL回反復。
- reverse: u→`オ`をL回反復、v→`ア`をL回反復。
- 元の引用外textは不変。goldは元goldへ同じ全単射を適用する。
  語順やgoldを見て改名先を変えない。
- 行順は元dev順、その中でL昇順、forward/reverse順。

224×8=1792対応行/arm/seed。これは開発用介入で、学習・校正・checkpoint選択に使わない。
長さと文字内容/位置は完全には切り分けられないため、失敗を「長さだけの因果効果」と呼ばない。
診断を先に見てからOPAQUEを設計する手順は禁止。全OPAQUE学習保存後にまとめて測る。

R2文書はEと同じcontext_a train40/dev_tune8だけ。元のsource/textを使い、改名しない。
本文11行は入力から抽出するが、6個体/5辺という正解構造へ補修しない。
doc単位の全候補・top1事実・出典・復元世界を保存してからgoldを採点器へ渡す。
RAW/OPAQUEの元train・元dev・介入・R2文書は、各armのR3-F checkpointで同じ推論経路を使う。
Eの保存結果は履歴上の参考値として別掲できるが、F armの比較・gate判定には混ぜない。

### 独立性を誇張しない監査

- 元train/dev224行は各28対・8語を共有し、独立224世界ではない。
- 引用内部を消したtext骨格は、E train/dev各4種類、R2はそのうち2種類。
  出現番号maskの差も含めたモデル入力の異なり数を別記する。
- 介入1792行は同じ文字列に縮約され、raw textは32種類となる設計。
  これらの件数をコードで検算し、骨格重複を隠さない。期待と不一致なら学習前に停止。
- FでR2に成功しても、既知骨格の正しい値復元であり、新文型の理解とは言わない。
- 介入元と派生は同じdev用途を継承。元row_idと変換写像を保持する。

## 5. 固定学習・資源・実行順

seed0/1/2、各arm各seed2000更新、batch16（28対から異なる2対×8文）。
Eと同じUnicode順28対、`Random(10000+seed).sample`。全2000バッチをEの記録とSHA照合。
Eと同じ初期化順・`torch.manual_seed(seed)`、モデル全initial_state digestをE reportと一致させる。
両armで同じ初期stateと同一バッチ列を使い、入力表現だけを変えて**ゼロから再学習する**。
E checkpointから学習再開しない。E既存checkpointをRAW armの予測に使わない。
一致しない環境/モデルを勝手に代替しない。torchはEと同じ `2.7.1+cu118`。

AdamW lr=.001, betas=(.9,.999),eps=1e-8,weight_decay=.01、global clip1、
float32、TF32無効、threads4。曲線0/100/250/500/1000/2000、最終checkpointのみ。
早期終了/最良モデル選択/温度/回答閾値変更なし。全パラメータを学習。
各arm/seed学習300秒、合計1800秒、RAM/VRAM各8GiB。各seedの時計はモデル初期化・初期state hash開始直前に開始し、最終checkpointとseed reportの保存後に停止する。
凍結後評価は各arm300秒、両arm合計600秒以内、RAM/VRAM各8GiB以内。各arm時計は最初のcheckpoint読込直前に開始し、そのarmのcheckpoint読込・全予測・復元・gold採点・arm別rename-invariance集計・arm別report保存後に停止する。
両arm共通のpaired比較・gate集計・最終summary保存はRAW checkpoint読込直前に開始した別のaggregate時計に含め、合計600秒以内に完了する。arm別300秒とaggregate 600秒の両方を満たすこと。時間上限・測定手順は実行前に固定し、超過時は失敗証跡を残して停止する。両armを逐次測定し、予測batch16固定。
RAMはLinux process peak RSS、VRAMはPyTorch peak reserved/allocatedを測り、checkpoint読込から保存までを含める。
非有限値、OOM、上限超過は失敗証跡を残して停止。予算拡張・CPU退避・再試行なし。

実行順:

1. Eの実験報告・レビュー・履歴を確定。E旧source/artifactsは修正しない。
2. 以下の信頼するSHAでEとR2を認証し、Fの新規教材/介入写像を生成・検査。
3. 独立担当が契約・可逆対応・全介入gold移送・コード・対象テストをレビュー。
   F source/contract/data SHAを記録し、実行前に同一性を照合。
4. RAW、次にOPAQUEの各3seedを学習し、全checkpointを保存してtraining-completeを記録。
5. 各armの元train、元dev、介入、R2文書を測定。
   RAWを全て測定・保存してからOPAQUEを全て測定・保存する。各区分内はseed昇順、元行順。
   OPAQUEでは本文と出現順maskだけをモデルへ渡す。
6. 保存予測から集計。E旧結果は参考値として区別して併記。独立結果照合、対象/公式全テスト、範囲/diff検査、報告・限定コミット。
7. 成否を問わず停止。R3-Gの実装へ自動的に進まない。

## 6. 指標と合否（実行後変更禁止）

OPAQUEは**全3seed**で以下すべて成立した場合だけ、この限定読解器を成立とする。

| gate | 基準 |
|---|---|
| 元train | 型＋両項の完全一致224/224 |
| 元dev | 同224/224 |
| 改名介入 | 同1792/1792、各8条件の224/224も表示 |
| 文書 | 名前/辺/出典込みの完全一致train40/40＋dev_tune8/8 |
| 改名不変性 | 整列した各介入確率と元dev確率の最大絶対差≤1e-6、rtol=0 |
| 一意性 | OPAQUE自身の全seed・final-checkpoint評価予測（train/dev/介入/R2文書内の全fact）で最大logit完全同点0件 |
| 構造 | 両armのoccurrence mask整列、OPAQUE token列の改名不変、元文字列復元を全件検証 |

1e-6はFP32比較の数値許容差であって、意味・回答確信の閾値ではない。
同点検査は保存した丸め前logitの完全等値で行い、表示した確率の丸めを使わない。
同点時はargmax先頭を機械的な診断用prediction列に保存してもよいが、正解とは数えない。
OPAQUEの同点はgate失敗。RAWの同点はRAWの一意率として報告し、OPAQUEのgateには影響させない。
学習curve step 0/100/250/500/1000/2000の予測は最適化過程の診断値であり、final-checkpoint gateには含めない。curveのtie件数は全て報告し、隠さない。

RAWは成功/失敗をそのまま報告し、期待した失敗が出ることをgateにしない。
元/介入の完全一致、Name/Owns混同行列、引数対応、同点、NLL、条件別・seed別成績、
正準候補確率の最大変化とtop1変化数、候補到達率、骨格数と共有率、復元競合を記録。
各armのunique-correct数/全行数、unique-accuracy、tie数を別々に報告する。
paired fix/breakは両armともtop1が一意な同一行だけで計算し、RAW tieのみ/OPAQUE tieのみ/両方tieの件数を別掲する。
どちらの失敗も消してから採点しない。
時間/ピークRAM/VRAM/推論latency/初期・最終state/全batchとcheckpointSHAを保存。
FのRAW/OPAQUE学習費用をそれぞれ計測し、既存Eの51.07秒とは区別する。
update数同等でもbyte数/FLOPs同等とは呼ばない。
名の長さを消すためOPAQUEは入力が短い。token数/処理byte数も比較表へ記録する。

回答coverage/選択的誤答/確認/校正は未接続なので非適用。候補外質量は未測定。
3seedや同骨格の反復行を独立標本とした有意差・信頼区間は算出しない。

## 7. 結果による判断

- OPAQUEの全gate成立: 「不透明な引用値を出現pointerで復元できる、既知骨格の局所読解器」としてのみ受理。
  次はR3-Gの質問起点/限定対象/回数と論理コアへの接続を設計。自然言語全般の受理ではない。
- RAWも同等に成立: この固定課題での読解能力は確認するが、OPAQUEがRAWより優れる/必要とは結論しない。
- OPAQUEのみ成立: この人工的・既知骨格の固定条件で、引用値除去が助けたという限定的証拠。自然文汎化とは言わない。
- RAWのみ成立: 不透明化はこの固定条件で役立たず、むしろ損なったと記録する。
- OPAQUE train不成立: 固定予算内の学習失敗。訓練を増やさず停止。
- OPAQUE train成立・同骨格dev/文書不成立: まず保存データで骨格/mask/対応表/組立てを監査。
  修正が必要でも測定済みrunを上書きしない。新しい実行は別承認・別版。
- 独立不変性検査失敗: 改名分離の実装/契約不成立。見かけの精度で受理しない。

F gateはこの局所読解器の受理だけを制御する。F不成立ならFを修正・再訓練してgateを追いかけず、
Fからの自然文→構造入力→回答というend-to-end主張は保留する。
所有者が別途求めているR3-G/Hの完了は止めないが、その場合は入力を独立に封印した構造化/oracle診断として分離し、
F不成立を成功扱いせず、自然日本語end-to-end結果と混同しない。
研究計画の「同じ仮説の2失敗で停止」は仮説単位で適用する。
EとFの不成立を、まだ成立した入力で試していない論理コア/解釈統合全体の2失敗とは数えない。

## 8. 信頼する入力（すべてSHA-256、データはraw bytes）

E設定を最初に照合し、その `source` 全件をCRLF→LF正規化後SHAで認証する。
認証前にGPUを初期化しない。パス名や自己申告review statusだけでは許可しない。

| ファイル（data/v3/r3e/以下） | SHA-256 |
|---|---|
| corpus-1/manifest.json | ccda0264a0b65ae9a6becef34f333d7efe6f1112a4e814cf5b2d4e7045bd9f9f |
| corpus-1/train.json | 4d7bf55a9baa11b8130b408277d6cf6aff49a6015278824fa7773c19bd5387c6 |
| corpus-1/dev_tune.json | 7d8dd5c226498ffff00fefaa238de70ba087945906497fa153b46df4190e47a2 |
| run-1/settings.json | cce51648257f7c919db02c00f8ca05874a2b01ebf3568b6a86d2e5c9fca1ebd1 |
| run-1/summary.json | 1c8eb1a4f9e204a90b52ad384ff91a57c12fa84ea10b4973b62a49c3f28ddaa4 |
| run-1/training-complete.json | 02ce49420eea1c63776fb92b412b596392764f43a450139342c6929abee2d848 |
| run-1/seed-0/checkpoint.pt | 76c054611d5de52d7b2c31fe20c15f05d0ab59ac251f9b512edc7a5536a37df8 |
| run-1/seed-1/checkpoint.pt | 05454d2491b384f11abd11182ddab069e7390812abecdb6a7e97e1fe961d3af0 |
| run-1/seed-2/checkpoint.pt | 8044b48a6f5bd096ed063445f69722d49ccbaf098e3797b31dd602af45132154 |
| run-1/seed-0/report.json | 10229e7300a54d05703d0cf7c5c7ba2f598a892d817bb9a59c4afaf107ecc3d1 |
| run-1/seed-1/report.json | 99cb8f3c313d8574a812c50342db1eb10d665837a00faab43c349ce28fde95d5 |
| run-1/seed-2/report.json | 55da058e718d01b9428039d5cda83515d1e710308702cf0cb745c0ca8e367cd7 |
| run-1/seed-0/world-predictions.json | 1a9e44a2eba06bb5fe171247de1d78c79a04cff320044be73452e94d06d53349 |
| run-1/seed-1/world-predictions.json | 3512cd8084c34ac573576b60e7a340db0d89ca329ff366e92bfcd3d689b2a07f |
| run-1/seed-2/world-predictions.json | e0399e73188117cfcb1b26fd5b54a245042068eb7dd32464312e62568307f521 |

Eのseed別reportにあるinitial_state/batch_sha256と初期化/再生成バッチを照合する。
R2は既存 `r3b.auth.authenticate` と固定manifest
`6fcb0aa7e5350de85198106a3244cf6149c4cdaddc46c1cc79f5f12bf88ad214` を使いtrain/dev_tuneだけを読む。
Eの `prepare` を呼んで既存資料を書き直さない。Eの `run` も呼ばない。

## 9. 実装の許可範囲・必須テスト

新規 `src/kotowake/v3/r3f/`、`scripts/r3f_*.py`、`tests/v3/test_r3f_*.py`、`data/v3/r3f/`、
本カードと `R3-F-opaque-identifiers-result.md`、README/tasksの状態同期のみ。
E結果報告の事実訂正は理由付きで可、旧E契約/source/data/resultsの改変は不可。
M0/M1/R1/R2/R3/R3-B〜E、v2、閾値、.claude/は保護。frozen/internal/blind/旧dev_evalを読まない。
モデル/API/コーパス取得、UI、出荷・公開、実験の自動追加は禁止。

モジュールはauth/data（検証・介入）/input（対応表）/run（学習・測定）程度に分け、CLIは薄くする。
`data/v3/r3f/corpus-1/` と `run-1/` を作り、既存runは再開/上書きせず拒否。
checkpointはローカルのみ、Gitへ入れない。JSONはLF、SHAはraw bytes。

必須テスト:

- 同じ `_` の二出現を潰さず、元の文字列/char span/byte spanへ可逆に戻せる。
- Unicode順逆転、1/2/4/8文字、引用外の同文字、元値が `_` の場合でも対応を保持。
- 正規化後token列不変、occurrence順へ整列したmask/候補対応が一致。
- NameとOwns、主体/対象交換、語順交換の正解を独立に確認。手書き正解規則はテスト内だけ。
- malformed/同値二引用/改行/元長さ超過の拒否、特殊token除外、source再送/競合の保持。
- 28対224行、8条件1792行、32raw text/4骨格の検算。介入がtrainingへ混入しない。
- 旧資料/自己整合だけの偽manifest/旧checkpoint/実行source改変をGPU前に拒否。
- 両arm全6checkpoint保存前のdev・介入・文書推論を禁止。goldは予測保存後の採点だけ。
- exact tie・非有限値・時間/メモリ超過・既存run拒否・全件完全一致と余分な辺/名前の検出。

実装時は対象テストと公式WSL全体テスト、独立レビュー、diff/許可パス検査を実施する。
設計レビュー完了後、実装・実験はこのカードの順序と固定gateに従って別runとして記録する。
