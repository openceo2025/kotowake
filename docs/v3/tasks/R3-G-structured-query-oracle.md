# R3-G — 構造化質問から論理コアへの oracle 診断

版: `r3g-structured-oracle.1` / 設計日: 2026-09-27
状態: **PASS_ONE_SHOT / Hの独立read-only監査でidentityと予測commitment照合済み**

bundle manifest SHA-256: `a2502c7c32fd15fc084d4102c81c1051dbb8b35b3e345c02beef5fd9c443e799`

runtime inputs SHA-256: `6156b83c9c0956ba01d80d50238b59b4615accddd259121a318c3eab30d75de2`

scorer gold SHA-256: `8da39474b979c55923d679ba2b3a849ca7f9e6598142f4590e6d0208afec4053`

独立実装/bundleレビュー: **APPROVED**（2026-09-27）。全576行を認証済みR2 train/dev_tuneからの投影と照合し不一致0。runtime/gold分離、候補列挙、R1経路、予測保存後のgold読込、呼出側digest固定を確認。reviewerはdev_eval・R3-F artifactsを読まず、G実験を実行していない。
実装前検証: R3-G専用15 passed、V3 853 passed、公式WSL2全体2449 passed / 2 warnings、`git diff --check` 合格。
実測: run-1は576/576 PASS（train 480/480、dev_tune 96/96、未完了0）。候補数・SHA・限定解釈は[R3-G結果](R3-G-structured-query-oracle-result.md)を参照。Hの独立read-only結果監査でG/Hの行対応、bundle identity、G予測commitmentを照合済み。ただしH監査者はscorer gold内容を開かず、Gのgold照合を独立再採点していない。

R3-F v2 run-1 は実装の欠落 import で失敗し、性能結果を生まなかった。現在は別IDのR3-F v3再測定が独立結果監査でPASSしている。G/Hはそれとは独立した構造化/oracle診断であり、日本語入力の証拠にしない。

## 1. 問いと範囲

この診断が問うのは、**既に構造化された世界と質問**から、起点・厳密な移動回数・任意の限定対象で許容参照先を求め、その参照候補を既存R1コンパイラ/推論器へ渡したとき、名前分布と回答経路が独立参照と一致するかである。

自然文を読み取らない。学習・校正をしない。R2の`dev_eval`、v2 frozen/internal/blind、R3-Fのrun-1/部分予測/checkpointを読まない。F の仮説判定、R3学習比較、製品採用を代替しない。

## 2. 信頼する入力と封印

唯一の入力源は `data/v3/r2/v2/`。呼出側に固定した manifest SHA-256 は `6fcb0aa7e5350de85198106a3244cf6149c4cdaddc46c1cc79f5f12bf88ad214`。`research_data.seal.load_split` で `train/training` 480件と `dev_tune/calibration` 96件だけを認証して読む。dev_tuneは診断専用で、閾値調整には使わない。dev_evalはロードしない。

事前生成して hash 固定するR3-G bundleは2ファイルに分離する:

- runtime `inputs.jsonl`: `row_id`, `split`, `world`, `query` のみ。`text`, `gold`, `proposal_refs`, `family_id`, `root_id`, `variant` を含めない。
- scorer-only `gold.jsonl`: `row_id`, `gold.accepted_refs`, `gold.names`, `gold.probabilities`, `gold.needs_clarification` のみ。予測artifact保存後にだけ読む。
- `manifest.json`: 契約版、R2 manifest SHA、各ファイルの件数/byte長/SHA、splitごとの行数を固定。

bundle manifest自身は自己hashや同梱SHAだけでは認証しない。manifest digestを呼出側固定の `TRUSTED_R3G_MANIFEST_SHA256` に置き、予測・採点の前に照合する。準備段階ではbundleを生成するだけで推論しない。独立担当が最終bundle bytes・監査・コードを確認し、そのdigestを固定した後だけrunを許可する。R3-Hは同じ固定digestとinput/gold SHAを要求する。

生成後のbundleは上書きしない。予測を全件保存・hash記録するまでscorerファイルを開かない。信頼SHA不一致、行対応/件数不一致、未知split、gold入力への混入は fail closed。

## 3. R3-Gの固定経路

runtime入力は構造化された `world={entities, edges, name_domain}` と `query={anchor,hops,focus}` のみ。

1. 入力型/登録ID/重複/範囲を検査する。entity 6、6個の一意なID/label、異なる有向edge 5、自己辺なし・DAG、重複なしname domain 2、各entityにちょうど1つのdomain内name、登録済みanchor/focus、`hops` 0..3、非空到達集合を要求する。これらはbundle生成時とruntimeの両方でfail closedに検査する。
2. 候補列挙APIは `entity_ids, edges, query` だけを受け取る。anchorから所有者→所有対象へ**ちょうどhops回**の到達集合を列挙し、許容候補ごとに少なくとも一つのwitness pathを保存する。経路数で重複個体に重みを足さない。focusがあれば到達集合との積集合を取る。name値、gold、proposal_refsは列挙関数へ渡さない。
3. 各許容参照先を一つの候補とする。各候補の `MeaningProgram` は6個体のname属性とその明示値、質問slotを持つ。M1/R1は各候補内の名前値を決める。所有辺の経路探索自体はこのR1コンパイル器が行うと主張しない。
4. 候補重みは各参照先に `Fraction(1, n)`、`search_complete=True`。`evaluate_program_batch`へ渡し、R1の回答分布・route・Traceを保存する。
5. 予測保存後、独立な `research_data.world_reference.evaluate_world` とR2 goldをscorer側で照合する。

runtime候補生成器は `world_reference` と scorer/gold module をimportしてはならない。scorerは予測生成関数を呼ばない。全参照先の名前が同じなら、参照個体が複数でもANSWERが期待される。異名ならCLARIFY。単一参照先ならその名前へANSWER。

## 4. 固定指標と受入

train/dev_tune別に、全件を次で報告する:

- 参照先集合 exact match / 個数 exact match
- names exact match、probabilitiesは各nameの最大絶対誤差`1e-12`以下（R1-A/Bの数値許容差）。許容参照先集合・support・routeは厳密比較し、epsilonで平滑化しない。
- 回答route一致、clarification必要性の一致
- R1候補別status、compile/inference予算、未解決質量
- input/prediction/gold分離の件数とSHA、family/root件数（独立標本数の主張には使わない）

受入は両split全件で、候補集合と独立参照が厳密一致、R2 goldの参照先/name/support/routeが独立参照と厳密一致、R1確率がgoldのFraction値に各`1e-12`以内、route一致、未解決質量0、Traceあり、fail-closed拒否テスト合格であること。失敗時は新しいR3-G版を作り、同一artifactを修正して再測定しない。

これはgold構造入力下の接続確認であり、日本語精度・未知組合せ汎化・学習効果・確率校正の証拠ではない。行は既存の48 familyからの派生で、独立観測として扱わない。統計的有意差は出さない。

## 5. 許可範囲と完了

許可する新規範囲: `src/kotowake/v3/r3g/`, `scripts/r3g_*.py`, `tests/v3/test_r3g_*.py`, `data/v3/r3g/`, 本カード/結果報告、および `docs/v3/tasks.md`・`docs/v3/README.md` の状態同期。

R1/core/R2/v2/R3-F実装・artifact/旧評価データ/依存は変更しない。対象テスト、公式WSL2全体テスト、`git diff --check`、独立コード/結果レビュー後に限定コミットする。
