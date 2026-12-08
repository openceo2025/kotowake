# R3-I — 入力表現の学習診断：実測完了、主判定はHOLD

記録日: 2026-11-15 / 契約 [r3i-input-representation.1](R3-I-input-representation-diagnostic.md) / 起点 `c917251`
run identity: `r3i-input-representation.1/run-1` / 成果物: `data/v3/r3i/run-1/`（gitignore領域）
状態: **MEASURED; 事前登録screenは HOLD**

12 job（4 arm × 3 seed）を一度だけ実行し、全job `stop=max_updates` で完走した。`failure.json` は生成されていない。
事前登録した主指標は3 seedすべてで正だったが、同じく事前登録したroute vetoが3 seedすべてで成立したため、
screenの判定は規定どおり **HOLD** である。実験工程の完了と仮説の成功は別である。

## 人間向けの結論

引用値の字面を隠し、出現位置から個体を同定させる入力表現にすると、**小世界の読み取りが大きく改善した**。
調整用96行での世界全体一致は、原文armの2〜4行から、長さ保存OPAQUEで14〜22行、短縮OPAQUEで52〜59行になった。
短縮OPAQUEでは、R3本体で全保留だった解釈統合routeが初めて回答を出し、3 seedとも29/96回答・誤答0になった。

ただし次の二点を同時に記録する。第一に、事前登録の主比較は長さ保存OPAQUE対原文であり、
短縮OPAQUEは副次・記述扱いである（契約§5）。第二に、**質問の深さ（hops）は4 armすべてで全く同一**であり、
常に1段と答える多数派崩壊がそのまま残った。入力表現は世界の読み取りを改善したが、深さ分類には何も効いていない。

日本語一般の理解、未知文型への汎化、1%安全性、製品採用はいずれも測っていない。
dev_tuneは校正に使う同一splitであり、独立した汎化推定ではない。

## 実装レビューで見つけた実行不能欠陥（測定前に修正）

契約§6-5の独立実装レビューで、`runner.py` のdev_tune予測呼び出しが
`arm` 引数の位置に出力pathを渡しており、引数が1つ不足していた。

```text
dev_tune call FAILS: missing a required argument: 'total_started'
train call binds OK
```

この欠陥は12 jobの学習完了後、最初のarmのtrain 480行の予測を保存した**後**に発火する。
`run()` は既存出力pathを拒否し、契約は同一run identityの再実行を禁じるため、
そのまま実行すればR3-I run-1は[R3-F run-1](R3-F-opaque-identifiers-result.md)と同じく
恒久的にUNMEASUREDになっていた。欠陥の種類（遅延経路での呼び出し不整合）もR3-Fと同一である。

修正に加え、同種の欠陥を将来も検出する回帰テストを2件追加した。

- `test_every_internal_call_site_binds_its_callee_signature`: r3i 3 moduleの全内部呼び出しを
  callee signatureへbindし、import対象の解決も確認する。欠陥を戻すと確実に失敗することを実測で確認した。
- `test_prediction_partition_records_the_dev_tune_arm_and_split`: dev_tune partitionの
  arm/splitが成果物に正しく記録されることを確認する。

測定前の事前検証として、学習ループ以外の全phase（符号化、教師信号の同一性契約、予測、構造採点、
校正、対別診断、primary screen、report直列化）を実データ480/96行×4 armで通し、
資源上限に対する実測余裕も確認した。独立レビュー担当はさらにcross-module・間接呼び出しを含む
120箇所のbindを再監査し、問題0件で **GO** とした。

## 事前登録した主判定

主指標は `OPAQUE_LENGTH_PRESERVING − RAW_FIRST_SEEN` の、dev_tune 8族等重み平均 `world_exact` 差。

| seed | 族平均差 | 8族の内訳 | 主指標条件 | route veto | seed判定 |
|---|---:|---|---|---|---|
| 0 | +0.1146 | +0.00, +0.00, +0.25, +0.00, +0.00, +0.00, +0.00, +0.67 | 満たす | 成立 | 不合格 |
| 1 | +0.1146 | +0.00, +0.00, +0.25, −0.08, +0.00, +0.00, +0.00, +0.75 | 満たす | 成立 | 不合格 |
| 2 | +0.2083 | +0.00, +0.00, +0.50, +0.50, +0.00, +0.00, +0.00, +0.67 | 満たす | 成立 | 不合格 |

**主指標（3 seedすべてで族平均差が正）は満たした。** screenがHOLDになった理由はroute vetoである。
vetoは `direct`/`top1`/`mixture` の各routeについて、両arm少なくとも1回答のcommitを要求する。
`top1` と `mixture` は両armとも3 seedすべてで回答0件（校正で閾値null）であり、
さらにseed 2では `direct` も基準armが0件だった。したがって回答分母0による不成立である。

判定は `decision: HOLD` / `meaning: exploratory_screen_only_not_confirmation_or_adoption`。
契約の規定どおり、閾値・指標・arm選択を事後に変更していない。
8族の内訳では差が出る族が2〜3族に集中しており、族平均の正は少数族に依存する。
3 seedは独立標本ではなく、8族を独立世界数として有意差・信頼区間・安全保証を主張しない。

## 構造読み取りの実測（4 arm × 3 seed）

`world_exact` は全名前割当と全有向辺の同時一致。分母は全行で、未完了行は0点として数える。

| arm | train world_exact (480) | dev_tune world_exact (96) |
|---|---|---|
| `LEGACY_RAW_SORTED` | 64 / 45 / 54 | 4 / 3 / 2 |
| `RAW_FIRST_SEEN` | 65 / 45 / 57 | 4 / 3 / 2 |
| `OPAQUE_LENGTH_PRESERVING` | 101 / 99 / 130 | 15 / 14 / 22 |
| `OPAQUE_SHORT` | 316 / 327 / 345 | 52 / 55 / 59 |

`LEGACY_RAW_SORTED` と `RAW_FIRST_SEEN` の差はほぼ無い。契約§1が指摘したslot順の値依存は
実在したが、この課題では測定可能なほどの寄与をしていない。slot順ではなく引用字面の除去が効いている。

| arm | dev_tune 名前割当 (576) | dev_tune 有向辺F1 | dev_tune 正解program到達 (96) | hops (96) |
|---|---|---|---|---|
| `LEGACY_RAW_SORTED` | 519 / 506 / 484 | .7271 / .6521 / .6479 | 61 / 49 / 57 | 80 / 80 / 80 |
| `RAW_FIRST_SEEN` | 519 / 506 / 486 | .7271 / .6521 / .6479 | 61 / 49 / 57 | 80 / 80 / 80 |
| `OPAQUE_LENGTH_PRESERVING` | 552 / 562 / 564 | .7438 / .7188 / .7354 | 61 / 59 / 65 | 80 / 80 / 80 |
| `OPAQUE_SHORT` | 575 / 573 / 572 | .8729 / .8771 / .8938 | 82 / 77 / 80 | 80 / 80 / 80 |

**hopsは4 arm・3 seed・両splitで完全に同一（train 400/480、dev_tune 80/96 = 83.33%）。**
これは常に多数派の1段を選ぶだけで到達する値であり、[R3-B](R3-B-diagnostic-result.md)の
argmax崩壊と同じ状態がそのまま残っている。入力表現の変更は深さ分類に一切寄与していない。
構造decodeの未完了は全arm・全seedで0件、anchorとfocusのargmaxは全件正解だった。

## 回答route（dev_tuneのみで校正）

校正はdev_tuneの経験的誤答率1%以下という既存規定による。回答0件の選択的誤答率は0%ではなくnullである。

| arm | mixture 回答/誤答（seed 0/1/2） | mixture coverage | mixture NLL | mixture Brier |
|---|---|---:|---|---|
| `LEGACY_RAW_SORTED` | 0/0, 0/0, 0/0 | 0.000 | ∞ | .3157 / .2875 / .4722 |
| `RAW_FIRST_SEEN` | 0/0, 0/0, 0/0 | 0.000 | ∞ | .3156 / .2875 / .4722 |
| `OPAQUE_LENGTH_PRESERVING` | 0/0, 0/0, 0/0 | 0.000 | ∞ | .3459 / .1901 / .2747 |
| `OPAQUE_SHORT` | 29/0, 29/0, 29/0 | 0.302 | .4857 / .5132 / .5021 | .1276 / .1537 / .1438 |

比較対象を正確に書く。[R3本体](R3-learning-result.md) run-1は本診断と同じ名前argmax復号・同じ校正手順で、
単一解釈も解釈統合も3 seedすべて回答0件だった。`OPAQUE_SHORT` は同じ復号・同じ校正のまま
3 seedとも29/96回答・誤答0になった。一方[R3-B](R3-B-diagnostic-result.md)は名前の確率を保持する
別の復号を使った診断で、dev_tuneで3/5/3件を回答している。したがって「統合routeが回答できたのは初めて」
ではなく、「固定名前復号のままで回答分母が0から29へ動いたのは今回が初めて」が正しい言い方である。
NLLが有限になったのも同armのmixtureのみで、他armは正解に正の質量があるのに予測が厳密0の行が残る。
不要確認は52件から23件へ減り、介入対の両方正解は1/32から22/32へ増えた。
`top1` は `OPAQUE_SHORT` でも3 seedとも回答0件であり、統合側だけが閾値を通った。

この比較はdev_tune 8族・96行の校正内であり、`mixture` 対 `top1` の事前登録比較でもない。
研究計画§7の継続基準（未見構造でcoverage +5ポイント、族単位paired、非劣性）はdev_evalの契約であって、
ここでは開いていない。したがって研究仮説の支持とは呼ばない。

## 限界と指標の読み方（独立レビュー指摘を反映）

- **`inventory_completion_rate` は語彙inventory完了率ではない。** 実際に測っているのは
  `execute_heads` の構造decode完了率である。lexical inventoryの失敗は予測段階でrun全体を
  停止させる設計なので、scoringへ到達したrunではこの成分は構造的に1.0になる。今回も全arm 1.0。
- **`edge_binary` をarm比較として読んではいけない。** 構造decodeが失敗した行では真陰性を
  全て加算するため、失敗したarmが25/30を得る。有向辺の評価はF1と `world_exact` を使う。
- **CUDA kernelの非決定性を無効化していない。** TF32は無効だが
  `use_deterministic_algorithms` は設定しておらず、R2/R3の先例と同じ条件である。
  同一seedのarmは初期state・batch列・（主比較では）tensor形状とdropout列まで一致するが、
  reduction順序由来の雑音は登録した表現差の外側に残る。seed別符号一致を表現効果の分離とは呼ばない。
- **`OPAQUE_SHORT` は長さ・後続位置・pool範囲が同時に変わる表現package**であり、
  契約§3のとおり「長さだけ」の因果効果とは呼ばない。主比較の
  `OPAQUE_LENGTH_PRESERVING` 対 `RAW_FIRST_SEEN` はbyte長・pool位置・slot順が一致し、
  引用内のbyte内容だけが異なる（実データ576行で検証済み）。
- dev_tuneは校正に使う同一splitで、独立8族しかない。`train` の数値はin-sample診断である。
- 共参照は引用境界と同一文字列の完全一致という字句前処理で与えており、学習結果ではない。

## 費用

| 項目 | 実測 | 上限 |
|---|---:|---:|
| 学習合計（12 job） | 800.9秒 | 21600秒 |
| 推論合計（12 job × 576行） | 46.9秒 | 1800秒 |
| report確定までの総壁時計 | 857.1秒 | 28800秒 |
| プロセスpeak RSS | 1.23 GiB | 8 GiB |
| job別peak VRAM予約 | 340〜374 MiB | 8 GiB |

全12 jobが500 updateを完遂した。推論latencyはdev_tuneで平均4.04〜4.47ms、最大7.12ms。
`OPAQUE_SHORT` の入力token総数は155,248で、他arm 162,864より短い。

## 保存と独立性

- 正本: `data/v3/r3i/run-1/` の `settings.json` / `checkpoint-index.json` / `result.json` / `result-index.json`、
  および各seed・各armの `training.json`、`predictions-train.json`、`predictions-dev_tune.json`、
  `post-prediction-scores.json`。checkpointはローカルのみでGit対象外。
- `identity_sha256`: `d809d1fe6b1ed35be14e40158e8e9634bf3555aed6050f0c238b6bc0c5357bfb`
- `result_sha256`: `7cf4675891892c2303ae7a3e719df0bc21ec60238e76aaa1114c64565a7eed45`
- caller-pinned R2 manifest: `6fcb0aa7e5350de85198106a3244cf6149c4cdaddc46c1cc79f5f12bf88ad214`
- `result-index.json` に198 artifactのSHA-256を記録。`protected_splits_loaded: []`。
- 読み込んだsplitは `train` 480行/40族と `dev_tune` 96行/8族のみ。
  `dev_eval`、旧frozen/blind/internal/consumedは参照していない。
- 予測は全件保存後にgold採点した。`family_id`/`variant` はscoring phaseでのみ参照した。
- 同一seedの4 armは初期state SHAとbatch列SHAが一致（`_assert_job_fairness` で検査）。
  12 checkpointのbarrier成立前に予測を開始していない。
- 実装レビューは実装担当から独立した担当が実施し、GO判定と9件の非致命指摘を提出した。
  うち3件（上記 `inventory_completion_rate`、`edge_binary`、CUDA非決定性）を本文に反映した。
- R3 run-1、R3-F run-1/run-2、R3-G/H run-1、R2成果物、M0/M1/v2実装は変更していない。
  追加学習・再試行・閾値変更・課金API・公開はない。
- 公式WSL2全体テスト: **2498 passed, 2 warnings**（第三者SWIG由来）。`git diff --check` 通過。

## 次の判断

screenは `HOLD` であり、新しい契約・独立レビュー・明示された評価権限なしに
表現の採用、dev_evalの開封、R4/R5への進行は行わない。今回の結果を見てarmを選び直したり、
同じrun内で再学習・閾値追加・seed追加もしていない。

測定から素直に出る次の切り分けは一つである。**世界の読み取りではなく、質問の深さ**。
hopsは4 armで完全に同一（dev_tune 80/96）であり、入力表現では動かないことが同条件で確定した。
[R3-C](R3-C-depth-probe-result.md)のクラス等重み学習はtrainのmacro recallを25%から47〜56%へ上げたが
dev_tuneの2段は全seed全滅だった。したがって次に設計するなら、OPAQUE表現を固定した上で
深さの学習信号を一単位で検証する契約になる。route vetoの回答分母0も、深さが1段固定である限り
質問解釈の候補集合が偏るため、同じ原因に由来する可能性がある（今回のデータでは分離していない）。

本記録は入力表現の診断結果である。日本語一般の解析能力、未知文型への転移、対話能力、
校正済み安全性、製品準備のいずれも示していない。
